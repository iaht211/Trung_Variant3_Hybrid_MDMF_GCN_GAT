from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hpmf_variant3.data import load_datasets495, make_folds, mask_test_positives
from hpmf_variant3.evaluate import binary_metrics, hard_case_flags
from hpmf_variant3.features import degree_features, pair_features, reliable_negative_confidence, sample_train_pairs
from hpmf_variant3.graph import build_adjacency, node_profiles
from hpmf_variant3.model import HPMFVariant3


def to_t(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def find_best_threshold(y_true, score, mode="fixed"):
    if mode == "fixed":
        return 0.5, binary_metrics(y_true, score, 0.5)
    best_t, best_score, best_metrics = 0.5, -1.0, None
    for t in np.linspace(0.05, 0.95, 91):
        m = binary_metrics(y_true, score, float(t))
        if mode == "val_f1":
            objective = m["f1"]
        elif mode == "val_recall_guarded":
            guard = (m["precision"] >= 0.8014) and (m["specificity"] >= 0.7761)
            objective = m["recall"] + 0.5 * m["f1"] + (1.0 if guard else -1.0)
        else:
            objective = m["f1"] + 0.35 * m["aupr"] + 0.10 * m["specificity"] + 0.05 * m["recall"]
        if objective > best_score:
            best_t, best_score, best_metrics = float(t), objective, m
    return best_t, best_metrics


def weighted_bce(logits, labels, weights):
    return F.binary_cross_entropy_with_logits(logits, labels, weight=weights)


def pairwise_rank_loss(logits, labels, margin=0.0):
    pos = logits[labels > 0.5]
    neg = logits[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return logits.new_tensor(0.0)
    n = min(pos.numel(), neg.numel())
    return F.softplus(-(pos[:n] - neg[:n] - margin)).mean()


def compute_loss(out, labels, weights, args, epoch):
    loss = weighted_bce(out["logits"], labels, weights)
    if args.branch_loss_weight > 0:
        branch_keys = ["logits_feature", "logits_mdmf", "logits_gcn", "logits_gat"]
        branch = torch.stack([weighted_bce(out[k], labels, weights) for k in branch_keys]).mean()
        loss = loss + args.branch_loss_weight * branch
    if args.rank_loss_weight > 0:
        loss = loss + args.rank_loss_weight * pairwise_rank_loss(out["logits"], labels, args.rank_margin)
    if args.mdmf_loss_weight > 0 and epoch < max(args.mdmf_warmup_epochs, 1):
        loss = loss + args.mdmf_loss_weight * weighted_bce(out["logits_mdmf_dot"], labels, weights)
    if args.gate_entropy_weight > 0 and epoch < args.gate_entropy_warmup:
        ent = 0.0
        for k in ["alpha", "gamma"]:
            p = out[k].clamp_min(1e-8)
            ent = ent + (p * p.log()).sum(dim=1).mean()
        loss = loss + args.gate_entropy_weight * ent
    return loss


def make_sample_weights(A_train, y, pairs, base_neg_weight, args):
    deg = degree_features(A_train, pairs)
    cold = deg[:, 4]
    weights = np.where(y > 0, 1.0, base_neg_weight).astype(np.float32)
    pos_boost = 1.0 + args.cold_pos_weight * cold
    neg_boost = 1.0 + args.cold_neg_weight * cold
    weights = np.where(y > 0, weights * pos_boost, weights * neg_boost)
    return weights.astype(np.float32)


def prepare_train_epoch(A_train, data, fit_pos, args, seed):
    pairs, y = sample_train_pairs(A_train, fit_pos, args.neg_ratio, seed)
    base_neg = reliable_negative_confidence(A_train, data.MFS, data.MSS, data.DSS, data.DFS, pairs)
    weights = make_sample_weights(A_train, y, pairs, base_neg, args)
    feats = pair_features(A_train, data.MFS, data.MSS, data.DSS, data.DFS, pairs)
    deg = degree_features(A_train, pairs)
    return pairs, y, weights, feats, deg


def predict(model, pairs, feats, deg, profiles, adj, device, batch_size=2048):
    model.eval()
    scores, gammas, alphas, mixes = [], [], [], []
    with torch.no_grad():
        for s in range(0, len(pairs), batch_size):
            sl = slice(s, s + batch_size)
            out = model(torch.as_tensor(pairs[sl], dtype=torch.long, device=device), to_t(feats[sl], device), to_t(deg[sl], device), profiles, adj)
            scores.append(out["score"].cpu().numpy())
            gammas.append(out["gamma"].cpu().numpy())
            alphas.append(out["alpha"].cpu().numpy())
            if out.get("mix") is not None:
                mixes.append(out["mix"].cpu().numpy())
    mix_arr = np.vstack(mixes) if mixes else None
    return np.concatenate(scores), np.vstack(gammas), np.vstack(alphas), mix_arr


def run_fold(data, fold_id, train_pos, test_pos, args, device):
    rng = np.random.default_rng(args.seed + fold_id)
    if args.threshold_mode == "fixed" or args.val_ratio <= 0:
        fit_pos, val_pos = train_pos, None
        A_train = mask_test_positives(data.A, test_pos)
    else:
        fit_pos, val_pos = train_test_split(train_pos, test_size=args.val_ratio, random_state=args.seed + fold_id)
        A_train = mask_test_positives(mask_test_positives(data.A, test_pos), val_pos)

    train_pairs, y_train, W_train, X_train, D_train = prepare_train_epoch(A_train, data, fit_pos, args, args.seed + fold_id)

    def build_eval(pos_pairs, seed_offset):
        unknown = np.argwhere(A_train == 0)
        local_rng = np.random.default_rng(args.seed + seed_offset + fold_id)
        neg = unknown[local_rng.choice(len(unknown), size=len(pos_pairs), replace=False)]
        pairs = np.vstack([pos_pairs, neg])
        labels = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg))]).astype(np.float32)
        return pairs, labels

    val_pairs, y_val = build_eval(val_pos, 2000) if val_pos is not None else (None, None)
    test_pairs, y_test = build_eval(test_pos, 1000)
    X_test = pair_features(A_train, data.MFS, data.MSS, data.DSS, data.DFS, test_pairs)
    D_test = degree_features(A_train, test_pairs)
    if val_pairs is not None:
        X_val = pair_features(A_train, data.MFS, data.MSS, data.DSS, data.DFS, val_pairs)
        D_val = degree_features(A_train, val_pairs)
    adj = build_adjacency(A_train, data.MFS, data.MSS, data.DSS, data.DFS, args.topk).to(device)
    profiles = node_profiles(A_train, data.MFS, data.MSS, data.DSS, data.DFS).to(device)

    model = HPMFVariant3(data.A.shape[0], data.A.shape[1], X_train.shape[1], profiles.shape[1], args.hidden, args.embed, args.mdmf_dim, args.dropout, args.decoder, args.graph_residual).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best, best_aupr, patience = None, -1, 0
    epochs = 2 if args.quick else args.epochs
    for epoch in tqdm(range(epochs), desc=f"fold {fold_id}", leave=False):
        if args.dynamic_negatives and epoch > 0:
            train_pairs, y_train, W_train, X_train, D_train = prepare_train_epoch(A_train, data, fit_pos, args, args.seed + fold_id + epoch * 997)
        model.train()
        order = rng.permutation(len(train_pairs))
        for s in range(0, len(order), args.batch_size):
            idx = order[s:s + args.batch_size]
            out = model(torch.as_tensor(train_pairs[idx], dtype=torch.long, device=device), to_t(X_train[idx], device), to_t(D_train[idx], device), profiles, adj)
            loss = compute_loss(out, to_t(y_train[idx], device), to_t(W_train[idx], device), args, epoch)
            opt.zero_grad(); loss.backward(); opt.step()
        eval_pairs, eval_y, eval_x, eval_d = (val_pairs, y_val, X_val, D_val) if val_pairs is not None else (test_pairs, y_test, X_test, D_test)
        score, _, _, _ = predict(model, eval_pairs, eval_x, eval_d, profiles, adj, device, args.batch_size)
        m = binary_metrics(eval_y, score)
        monitor = m["aupr"] + args.monitor_f1_weight * m["f1"]
        if monitor > best_aupr:
            best_aupr = monitor
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            break
    if best:
        model.load_state_dict(best)

    if val_pairs is not None:
        val_score, _, _, _ = predict(model, val_pairs, X_val, D_val, profiles, adj, device, args.batch_size)
        threshold, val_metrics = find_best_threshold(y_val, val_score, args.threshold_mode)
    else:
        threshold, val_metrics = 0.5, {}
    score, gamma, alpha, mix = predict(model, test_pairs, X_test, D_test, profiles, adj, device, args.batch_size)
    metrics = binary_metrics(y_test, score, threshold); metrics.update({"fold": fold_id, "threshold": threshold})
    hard_rows = []
    for name, flag in hard_case_flags(A_train, test_pairs).items():
        if flag.sum() > 1 and len(np.unique(y_test[flag])) > 1:
            row = binary_metrics(y_test[flag], score[flag], threshold); row.update({"fold": fold_id, "case": name, "threshold": threshold}); hard_rows.append(row)
    pred_df = pd.DataFrame({"fold": fold_id, "miRNA": test_pairs[:,0], "disease": test_pairs[:,1], "label": y_test, "score": score, "threshold": threshold, "gamma_mdmf": gamma[:,0], "gamma_gcn": gamma[:,1], "gamma_gat": gamma[:,2], "alpha_feature": alpha[:,0], "alpha_graph": alpha[:,1]})
    if mix is not None:
        pred_df[["mix_mlp", "mix_mdmf", "mix_gcn", "mix_gat"]] = mix
    gate_cols = [c for c in pred_df.columns if c.startswith(("gamma_", "alpha_", "mix_"))]
    gate = pred_df[gate_cols].mean().to_dict(); gate["fold"] = fold_id
    thresh_row = {"fold": fold_id, "threshold": threshold, **{f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float, np.floating))}}
    return metrics, hard_rows, gate, pred_df, thresh_row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out-dir", default="outputs/variant3_hybrid")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--neg-ratio", type=int, default=1)
    p.add_argument("--topk", type=int, default=20)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--embed", type=int, default=64)
    p.add_argument("--mdmf-dim", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--decoder", choices=["mlp", "dot", "hybrid"], default="hybrid")
    p.add_argument("--threshold-mode", choices=["fixed", "val_f1", "val_pareto", "val_recall_guarded"], default="fixed")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--branch-loss-weight", type=float, default=0.0)
    p.add_argument("--rank-loss-weight", type=float, default=0.0)
    p.add_argument("--rank-margin", type=float, default=0.0)
    p.add_argument("--mdmf-loss-weight", type=float, default=0.0)
    p.add_argument("--mdmf-warmup-epochs", type=int, default=10)
    p.add_argument("--gate-entropy-weight", type=float, default=0.0)
    p.add_argument("--gate-entropy-warmup", type=int, default=10)
    p.add_argument("--cold-pos-weight", type=float, default=0.0)
    p.add_argument("--cold-neg-weight", type=float, default=0.0)
    p.add_argument("--monitor-f1-weight", type=float, default=0.0)
    p.add_argument("--dynamic-negatives", action="store_true")
    p.add_argument("--graph-residual", action="store_true")
    args = p.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = load_datasets495(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows, hard, gates, preds, thresholds = [], [], [], [], []
    for fid, (tr, te) in enumerate(make_folds(data.A, args.folds, args.seed), 1):
        r, h, g, pr, th = run_fold(data, fid, tr, te, args, device)
        rows.append(r); hard.extend(h); gates.append(g); preds.append(pr); thresholds.append(th)
    pd.DataFrame(rows).to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(rows).mean(numeric_only=True).to_frame("mean").to_csv(out / "metric_summary.csv")
    pd.DataFrame(hard).to_csv(out / "hard_case_summary.csv", index=False)
    pd.DataFrame(gates).to_csv(out / "gate_summary.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "threshold_summary.csv", index=False)
    pd.concat(preds, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    print(pd.DataFrame(rows).mean(numeric_only=True))


if __name__ == "__main__":
    main()

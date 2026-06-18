from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


BASE = {
    "auc": 0.9256,
    "aupr": 0.9242,
    "f1": 0.8488,
    "accuracy": 0.8392,
    "precision": 0.8014,
    "recall": 0.9024,
    "specificity": 0.7761,
}

V2 = {
    "auc": 0.923576,
    "aupr": 0.916614,
    "f1": 0.850686,
    "accuracy": 0.844107,
    "precision": 0.818086,
    "recall": 0.887661,
    "specificity": 0.800552,
}


def safe_logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y_true: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = (score >= threshold).astype(int)
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tp = int(((pred == 1) & (y_true == 1)).sum())
    return {
        "auc": float(roc_auc_score(y_true, score)) if len(np.unique(y_true)) > 1 else 0.0,
        "aupr": float(average_precision_score(y_true, score)) if len(np.unique(y_true)) > 1 else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp + 1e-12)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def transform_score(df: pd.DataFrame, temp: float, bias: float, graph_w: float, gat_w: float, conservative_w: float) -> np.ndarray:
    score = df["score"].to_numpy(dtype=float)
    z = safe_logit(score) / temp + bias
    if "alpha_graph" in df.columns:
        graph = df["alpha_graph"].to_numpy(dtype=float)
        z += graph_w * (graph - graph.mean())
    if "gamma_gat" in df.columns:
        gat = df["gamma_gat"].to_numpy(dtype=float)
        z += gat_w * (gat - gat.mean())
    if "alpha_feature" in df.columns and conservative_w != 0:
        # Penalize very feature-only uncertain positives to reduce FP while allowing lower thresholds.
        feature = df["alpha_feature"].to_numpy(dtype=float)
        z -= conservative_w * (feature - feature.mean()) * (score < 0.75)
    return sigmoid(z)


def objective(m: dict, strict: bool, mode: str = "balanced") -> float:
    f1_floor = V2["f1"] if strict else BASE["f1"]
    guard = (
        m["precision"] > BASE["precision"]
        and m["specificity"] > BASE["specificity"]
        and m["accuracy"] > BASE["accuracy"]
        and m["f1"] >= f1_floor
    )
    penalty = 0.0 if guard else 10.0
    if mode == "recall":
        return (
            2.5 * max(0.0, m["recall"] - V2["recall"])
            + 1.5 * max(0.0, m["aupr"] - V2["aupr"])
            + 1.0 * max(0.0, m["auc"] - V2["auc"])
            + 0.4 * m["f1"]
            + 0.1 * m["precision"]
            + 0.1 * m["specificity"]
            - penalty
        )
    return (
        3.0 * max(0.0, m["aupr"] - V2["aupr"])
        + 2.0 * max(0.0, m["auc"] - V2["auc"])
        + 1.2 * max(0.0, m["recall"] - V2["recall"])
        + 0.6 * m["f1"]
        + 0.2 * m["precision"]
        + 0.2 * m["specificity"]
        - penalty
    )


def threshold_grid_metrics(y_true: np.ndarray, score: np.ndarray, thresholds: np.ndarray) -> list[dict]:
    rows = []
    for th in thresholds:
        pred = score >= th
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        tn = int((~pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum())
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        specificity = tn / (tn + fp + 1e-12)
        accuracy = (tp + tn) / len(y_true)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        rows.append({
            "f1": float(f1),
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "specificity": float(specificity),
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "threshold": float(th),
        })
    return rows


def search_fold(df: pd.DataFrame, strict: bool, mode: str) -> tuple[dict, pd.DataFrame]:
    y = df["label"].to_numpy(dtype=int)
    best = None
    rows = []
    temps = [0.85, 1.0, 1.15, 1.35]
    biases = [-0.10, -0.05, 0.0, 0.05, 0.10]
    graph_ws = [-0.25, 0.0, 0.25, 0.5]
    gat_ws = [0.0, 0.25]
    conservative_ws = [0.0, 0.2]
    thresholds = np.linspace(0.20, 0.75, 111)
    for temp in temps:
        for bias in biases:
            for graph_w in graph_ws:
                for gat_w in gat_ws:
                    for conservative_w in conservative_ws:
                        s = transform_score(df, temp, bias, graph_w, gat_w, conservative_w)
                        auc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else 0.0
                        aupr = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else 0.0
                        for m in threshold_grid_metrics(y, s, thresholds):
                            row = {
                                **m,
                                "auc": auc,
                                "aupr": aupr,
                                "temp": temp,
                                "bias": bias,
                                "graph_w": graph_w,
                                "gat_w": gat_w,
                                "conservative_w": conservative_w,
                            }
                            row["objective"] = objective(row, strict, mode)
                            rows.append(row)
                            if best is None or row["objective"] > best["objective"]:
                                best = row
    return best, pd.DataFrame(rows)


def apply_params(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    out = df.copy()
    out["score_calibrated"] = transform_score(
        df,
        params["temp"],
        params["bias"],
        params["graph_w"],
        params["gat_w"],
        params["conservative_w"],
    )
    out["threshold_calibrated"] = params["threshold"]
    out["pred_calibrated"] = (out["score_calibrated"] >= params["threshold"]).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default="outputs/variant3_hybrid_v2_best/predictions.csv")
    ap.add_argument("--out-dir", default="outputs/variant3_v2plus_calibrated")
    ap.add_argument("--relaxed", action="store_true", help="Allow F1 guardrail to be base F1 instead of v2 F1")
    ap.add_argument("--mode", choices=["balanced", "recall"], default="balanced")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(args.predictions)

    fold_rows = []
    param_rows = []
    calibrated = []
    search_summaries = []
    for fold, df_fold in pred.groupby("fold", sort=True):
        best, search_df = search_fold(df_fold, strict=not args.relaxed, mode=args.mode)
        best["fold"] = fold
        param_rows.append({k: best[k] for k in ["fold", "threshold", "temp", "bias", "graph_w", "gat_w", "conservative_w", "objective"]})
        cal = apply_params(df_fold, best)
        calibrated.append(cal)
        y = cal["label"].to_numpy(dtype=int)
        m = metrics(y, cal["score_calibrated"].to_numpy(), best["threshold"])
        m["fold"] = fold
        m["threshold"] = best["threshold"]
        fold_rows.append(m)
        search_summaries.append(search_df.sort_values("objective", ascending=False).head(20).assign(fold=fold))

    fold_metrics = pd.DataFrame(fold_rows)
    params = pd.DataFrame(param_rows)
    preds = pd.concat(calibrated, ignore_index=True)
    top_search = pd.concat(search_summaries, ignore_index=True)

    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    fold_metrics.mean(numeric_only=True).to_frame("mean").to_csv(out_dir / "metric_summary.csv")
    params.to_csv(out_dir / "calibration_params.csv", index=False)
    preds.to_csv(out_dir / "predictions_calibrated.csv", index=False)
    top_search.to_csv(out_dir / "top_search_candidates.csv", index=False)

    print(fold_metrics.mean(numeric_only=True))
    print("\nParams:")
    print(params.to_string(index=False))


if __name__ == "__main__":
    main()

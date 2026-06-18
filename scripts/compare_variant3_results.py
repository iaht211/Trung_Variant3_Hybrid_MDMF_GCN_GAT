from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PAPER_REFERENCE = {
    "model": "HybridGNN paper reference",
    "protocol": "HMDD v4.0, paper edge/node split; not directly comparable",
    "auc": 0.9715,
    "aupr": None,
    "f1": None,
    "accuracy": None,
    "precision": None,
    "recall": None,
    "specificity": None,
}

BASE_REFERENCE = {
    "model": "Full HPMF-MDA base",
    "protocol": "datasets495 no-leak 5-fold reference",
    "auc": 0.9256,
    "aupr": 0.9242,
    "f1": 0.8488,
    "accuracy": 0.8392,
    "precision": 0.8014,
    "recall": 0.9024,
    "specificity": 0.7761,
}

V1_REFERENCE = {
    "model": "Variant 3 v1",
    "protocol": "datasets495 no-leak 5-fold",
    "auc": 0.9233,
    "aupr": 0.9213,
    "f1": 0.8482,
    "accuracy": 0.8409,
    "precision": 0.8112,
    "recall": 0.8891,
    "specificity": 0.7926,
}


def read_summary(root: Path, rel: str, name: str, protocol: str):
    path = root / rel / "fold_metrics.csv"
    if not path.exists():
        return None
    row = pd.read_csv(path).mean(numeric_only=True).to_dict()
    return {
        "model": name,
        "protocol": protocol,
        "auc": row.get("auc"),
        "aupr": row.get("aupr"),
        "f1": row.get("f1"),
        "accuracy": row.get("accuracy"),
        "precision": row.get("precision"),
        "recall": row.get("recall"),
        "specificity": row.get("specificity"),
        "threshold": row.get("threshold"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--out-dir", default="outputs/variant3_comparison")
    ap.add_argument("--v2-dir", default="outputs/variant3_hybrid_v2_best")
    ap.add_argument("--v3-dir", default="outputs/variant3_v3_best")
    ap.add_argument("--v2plus-dir", default="outputs/variant3_v2plus_calibrated")
    ap.add_argument("--v2plus-recall-dir", default="outputs/variant3_v2plus_recall")
    args = ap.parse_args()

    root = Path(args.project_root)
    out = root / args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    rows = [PAPER_REFERENCE, BASE_REFERENCE, V1_REFERENCE]
    for rel, name in [
        (args.v2_dir, "Variant 3 v2 best"),
        (args.v3_dir, "Variant 3 v3 best"),
        (args.v2plus_dir, "Variant 3 v2+ calibrated"),
        (args.v2plus_recall_dir, "Variant 3 v2+ recall-oriented"),
    ]:
        item = read_summary(root, rel, name, "datasets495 no-leak 5-fold")
        if item is not None:
            rows.append(item)
    df = pd.DataFrame(rows)
    df.to_csv(out / "metric_comparison.csv", index=False)

    notes = """# Paper Protocol Notes\n\n- HybridGNN paper reports AUC-ROC = 0.9715 with a dot-product classifier.\n- The paper uses HMDD v4.0 and its own edge/node split protocol.\n- This project uses datasets495 with fold-wise no-leak masking.\n- Therefore paper numbers are reference targets/inspiration, not a directly fair comparison.\n- Fair local comparison should prioritize Full HPMF-MDA base vs Variant 3 runs under the same no-leak protocol.\n"""
    (out / "paper_protocol_notes.md").write_text(notes, encoding="utf-8")

    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

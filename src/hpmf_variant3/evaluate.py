from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def binary_metrics(y_true: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> dict:
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y_true, score) if len(np.unique(y_true)) > 1 else np.nan,
        "aupr": average_precision_score(y_true, score),
        "f1": f1_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / max(tn + fp, 1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def hard_case_flags(A_train: np.ndarray, pairs: np.ndarray, quantile: float = 0.2) -> dict[str, np.ndarray]:
    md = A_train.sum(axis=1)
    dd = A_train.sum(axis=0)
    mt = np.quantile(md, quantile)
    dt = np.quantile(dd, quantile)
    low_m = md[pairs[:, 0]] <= mt
    low_d = dd[pairs[:, 1]] <= dt
    return {"low_miRNA": low_m, "low_disease": low_d, "low_pair": low_m | low_d}

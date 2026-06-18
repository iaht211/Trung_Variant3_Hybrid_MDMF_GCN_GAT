from __future__ import annotations

import numpy as np


def degree_features(A_train: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    m_deg = A_train.sum(axis=1)
    d_deg = A_train.sum(axis=0)
    max_m = max(float(m_deg.max()), 1.0)
    max_d = max(float(d_deg.max()), 1.0)
    dm = m_deg[pairs[:, 0]] / max_m
    dd = d_deg[pairs[:, 1]] / max_d
    cold_m = 1.0 - dm
    cold_d = 1.0 - dd
    cold_pair = np.maximum(cold_m, cold_d)
    return np.stack([m_deg[pairs[:, 0]], d_deg[pairs[:, 1]], dm, dd, cold_pair], axis=1).astype(np.float32)


def pair_features(A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    m = pairs[:, 0]
    d = pairs[:, 1]
    deg = degree_features(A_train, pairs)
    return np.concatenate([MFS[m], MSS[m], DSS[d], DFS[d], A_train[m], A_train[:, d].T, deg], axis=1).astype(np.float32)


def reliable_negative_confidence(A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    out = np.ones(len(pairs), dtype=np.float32)
    m_sim = np.maximum(MFS, MSS)
    d_sim = np.maximum(DSS, DFS)
    for k, (m, d) in enumerate(pairs):
        pos_m = np.where(A_train[:, d] > 0)[0]
        pos_d = np.where(A_train[m, :] > 0)[0]
        sm = float(m_sim[m, pos_m].max()) if len(pos_m) else 0.0
        sd = float(d_sim[d, pos_d].max()) if len(pos_d) else 0.0
        out[k] = np.clip(1.0 - 0.5 * (sm + sd), 0.1, 1.0)
    return out


def sample_train_pairs(A_train: np.ndarray, pos_pairs: np.ndarray, neg_ratio: int, seed: int):
    rng = np.random.default_rng(seed)
    unknown = np.argwhere(A_train == 0).astype(np.int64)
    n_neg = min(len(unknown), len(pos_pairs) * neg_ratio)
    neg = unknown[rng.choice(len(unknown), size=n_neg, replace=False)]
    pairs = np.vstack([pos_pairs, neg])
    labels = np.concatenate([np.ones(len(pos_pairs)), np.zeros(len(neg))]).astype(np.float32)
    perm = rng.permutation(len(pairs))
    return pairs[perm], labels[perm]

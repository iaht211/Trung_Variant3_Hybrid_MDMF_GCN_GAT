from __future__ import annotations

import numpy as np
import torch


def _topk_edges(sim: np.ndarray, k: int, offset: int = 0):
    edges = []
    n = sim.shape[0]
    for i in range(n):
        idx = np.argsort(sim[i])[-(k + 1):]
        for j in idx:
            if i != j and sim[i, j] > 0:
                edges.append((offset + i, offset + int(j), float(sim[i, j])))
    return edges


def build_adjacency(A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray, topk: int = 20) -> torch.Tensor:
    m, d = A_train.shape
    n = m + d
    edges = []
    edges += _topk_edges(np.maximum(MFS, MSS), topk, 0)
    edges += _topk_edges(np.maximum(DSS, DFS), topk, m)
    pos = np.argwhere(A_train > 0)
    for i, j in pos:
        edges.append((int(i), m + int(j), 1.0))
        edges.append((m + int(j), int(i), 1.0))
    adj = np.eye(n, dtype=np.float32)
    for i, j, w in edges:
        adj[i, j] = max(adj[i, j], w)
        adj[j, i] = max(adj[j, i], w)
    deg = adj.sum(axis=1)
    deg_inv = np.power(np.maximum(deg, 1e-8), -0.5)
    norm = deg_inv[:, None] * adj * deg_inv[None, :]
    return torch.tensor(norm, dtype=torch.float32)


def node_profiles(A_train: np.ndarray, MFS: np.ndarray, MSS: np.ndarray, DSS: np.ndarray, DFS: np.ndarray) -> torch.Tensor:
    m_feat = np.concatenate([MFS, MSS, A_train], axis=1)
    d_feat = np.concatenate([DSS, DFS, A_train.T], axis=1)
    width = max(m_feat.shape[1], d_feat.shape[1])
    def pad(x):
        return np.pad(x, ((0, 0), (0, width - x.shape[1])))
    return torch.tensor(np.vstack([pad(m_feat), pad(d_feat)]), dtype=torch.float32)

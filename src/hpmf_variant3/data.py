from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold


@dataclass
class MDAData:
    A: np.ndarray
    MFS: np.ndarray
    MSS: np.ndarray
    DSS: np.ndarray
    DFS: np.ndarray


def _load_matrix(path: Path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float32)


def load_datasets495(data_dir: str | Path) -> MDAData:
    root = Path(data_dir)
    A = _load_matrix(root / "interaction.txt")
    MFS = _load_matrix(root / "M_FSM.txt")
    MSS = _load_matrix(root / "M_GSM.txt")
    DSS = (_load_matrix(root / "D_SSM1.txt") + _load_matrix(root / "D_SSM2.txt")) / 2.0
    DFS = _load_matrix(root / "D_GSM.txt")
    return MDAData(A=(A > 0).astype(np.float32), MFS=MFS, MSS=MSS, DSS=DSS, DFS=DFS)


def positive_pairs(A: np.ndarray) -> np.ndarray:
    return np.argwhere(A > 0).astype(np.int64)


def make_folds(A: np.ndarray, n_splits: int = 5, seed: int = 42):
    pos = positive_pairs(A)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in kf.split(pos):
        yield pos[train_idx], pos[test_idx]


def mask_test_positives(A: np.ndarray, test_pos: np.ndarray) -> np.ndarray:
    A_train = A.copy()
    A_train[test_pos[:, 0], test_pos[:, 1]] = 0.0
    return A_train

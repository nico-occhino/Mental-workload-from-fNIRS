"""PyTorch dataset and normalization utilities for fNIRS windows."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset


def compute_train_normalization(X_train: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise mean/std using only training windows.

    ``X_train`` has shape ``[N, T, C]``. We average over samples and timesteps
    because each channel has its own physical scale, while time positions within
    a window should not get separate statistics. Validation/test data must use
    these training statistics to avoid leakage.
    """

    if X_train.ndim != 3:
        raise ValueError(f"Expected [N,T,C], got {X_train.shape}")
    mean = X_train.mean(axis=(0, 1), keepdims=True).astype(np.float32)
    std = X_train.std(axis=(0, 1), keepdims=True).astype(np.float32)
    std = np.maximum(std, eps)
    return mean, std


def apply_normalization(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Apply training-set normalization statistics to an array."""

    return ((X - mean) / std).astype(np.float32)


def load_processed_arrays(processed_dir: str | Path, task: Literal["binary", "multiclass"] = "binary") -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load processed arrays and filter labels for the requested task."""

    processed_dir = Path(processed_dir)
    X = np.load(processed_dir / "X.npy")
    y_name = "y_binary.npy" if task == "binary" else "y_multiclass.npy"
    y = np.load(processed_dir / y_name)
    subject_ids = np.load(processed_dir / "subject_ids.npy", allow_pickle=True).astype(str)
    chunk_ids = np.load(processed_dir / "chunk_ids.npy", allow_pickle=True)
    if task == "binary":
        mask = y >= 0
        X, y, subject_ids, chunk_ids = X[mask], y[mask], subject_ids[mask], chunk_ids[mask]
        if not set(np.unique(y).tolist()).issubset({0, 1}):
            raise ValueError("Binary labels must be 0/1 after filtering.")
    return X.astype(np.float32), y.astype(np.int64), subject_ids, chunk_ids


class FnIRSWindowDataset(Dataset):
    """Dataset returning one 30-second fNIRS window at a time.

    The canonical sample shape is ``[time, channels] == [150, 8]``. CNN and
    EEGNet models transpose or reshape internally, which keeps the data loader
    simple and lets the model files explain their own tensor conventions.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        subject_ids: np.ndarray,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        """Create a dataset from already split arrays."""

        if X.ndim != 3:
            raise ValueError(f"Expected X [N,T,C], got {X.shape}")
        if len(X) != len(y) or len(X) != len(subject_ids):
            raise ValueError("X, y, and subject_ids must have matching lengths.")
        self.X = apply_normalization(X, mean, std) if mean is not None and std is not None else X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.subject_ids = subject_ids.astype(str)

    def __len__(self) -> int:
        """Return the number of windows."""

        return len(self.X)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Return ``(x, y, subject_id)`` for one window."""

        x = torch.as_tensor(self.X[index], dtype=torch.float32)
        y = torch.as_tensor(self.y[index], dtype=torch.long)
        return x, y, self.subject_ids[index]


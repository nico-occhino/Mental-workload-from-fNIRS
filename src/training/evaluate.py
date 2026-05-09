"""Evaluation helpers for PyTorch models."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_torch(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``y_true``, ``y_pred``, and subject IDs for a data loader."""

    model.eval()
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_subjects: list[str] = []
    for x, y, subject_ids in loader:
        x = x.to(device)
        logits = model(x)
        pred = logits.argmax(dim=1).cpu().numpy()
        all_pred.append(pred)
        all_true.append(y.numpy())
        all_subjects.extend(list(subject_ids))
    return np.concatenate(all_true), np.concatenate(all_pred), np.asarray(all_subjects, dtype=str)


def evaluate_loss(model: torch.nn.Module, loader: DataLoader, criterion: torch.nn.Module, device: torch.device) -> tuple[float, float]:
    """Compute average loss and accuracy for a loader."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * len(y)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += len(y)
    return total_loss / max(total, 1), total_correct / max(total, 1)


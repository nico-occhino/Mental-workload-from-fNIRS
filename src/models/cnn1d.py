"""Compact 1D CNN for fNIRS time series."""

from __future__ import annotations

import torch
from torch import nn


class CNN1D(nn.Module):
    """Temporal convolutional baseline.

    Input windows arrive as ``[batch, time, channels]``. PyTorch ``Conv1d``
    expects ``[batch, channels, time]``, so the forward pass transposes once at
    the boundary and keeps the dataset representation scientifically natural.
    """

    def __init__(self, channels: int = 8, num_classes: int = 2, kernel_size: int = 5, dropout: float = 0.2) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.features = nn.Sequential(
            nn.Conv1d(channels, 32, kernel_size=kernel_size, padding=padding),  # [B,8,150] -> [B,32,150]
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(32, 64, kernel_size=kernel_size, padding=padding),  # local temporal motifs
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(64, 128, kernel_size=kernel_size, padding=padding),  # higher-level patterns
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.AdaptiveAvgPool1d(1),  # average over time -> [B,128,1]
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for input ``x`` shaped ``[B,T,C]``."""

        x = x.transpose(1, 2)  # [B,T,C] -> [B,C,T]
        x = self.features(x)
        x = x.squeeze(-1)  # [B,128,1] -> [B,128]
        return self.classifier(x)


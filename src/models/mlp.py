"""Simple multilayer perceptron baseline."""

from __future__ import annotations

import torch
from torch import nn


class FnIRSMLP(nn.Module):
    """Flatten a full fNIRS window and classify it with dense layers."""

    def __init__(self, time_steps: int = 150, channels: int = 8, hidden_dim: int = 256, dropout: float = 0.3, num_classes: int = 2) -> None:
        super().__init__()
        input_dim = time_steps * channels
        self.net = nn.Sequential(
            nn.Flatten(),  # [B, 150, 8] -> [B, 1200]
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for ``x`` shaped ``[B,T,C]``."""

        return self.net(x)


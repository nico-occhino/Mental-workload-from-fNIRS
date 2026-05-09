"""EEGNet-inspired compact architecture for fNIRS windows."""

from __future__ import annotations

import torch
from torch import nn


class EEGNetFNIRS(nn.Module):
    """Small BCI-style network using temporal and depthwise channel filters.

    EEGNet was designed for EEG, but the idea transfers well as a compact
    baseline: first learn temporal filters, then learn channel-combination
    filters, then use a separable convolution to refine the representation.
    """

    def __init__(self, time_steps: int = 150, channels: int = 8, num_classes: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        f1 = 8
        depth_multiplier = 2
        f2 = f1 * depth_multiplier
        self.block1 = nn.Sequential(
            # Dataset gives [B,T,C]. Forward reshapes to [B,1,C,T].
            nn.Conv2d(1, f1, kernel_size=(1, 32), padding=(0, 16), bias=False),
            nn.BatchNorm2d(f1),
            # Depthwise convolution spans all fNIRS channels and learns spatial mixtures.
            nn.Conv2d(f1, f2, kernel_size=(channels, 1), groups=f1, bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            # Separable temporal convolution: depthwise temporal filtering.
            nn.Conv2d(f2, f2, kernel_size=(1, 16), padding=(0, 8), groups=f2, bias=False),
            # Pointwise convolution mixes the depthwise outputs cheaply.
            nn.Conv2d(f2, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, time_steps, channels)
            flat_dim = self._forward_features(dummy).shape[1]
        self.classifier = nn.Linear(flat_dim, num_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return flattened features before the final classifier."""

        x = x.transpose(1, 2).unsqueeze(1)  # [B,T,C] -> [B,1,C,T]
        x = self.block1(x)  # [B,F2,1,T/4]
        x = self.block2(x)  # [B,F2,1,T/32 approximately]
        return x.flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits."""

        return self.classifier(self._forward_features(x))


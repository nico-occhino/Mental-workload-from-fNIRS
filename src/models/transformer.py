"""Transformer encoder for fNIRS mental workload classification."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for sequence order."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        position = torch.arange(max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # [1,max_len,d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add position information to projected tokens."""

        return x + self.pe[:, : x.size(1)]


class FnIRSTransformer(nn.Module):
    """Compact Transformer encoder for windows shaped ``[B,150,8]``."""

    def __init__(
        self,
        channels: int = 8,
        num_classes: int = 2,
        d_model: int = 64,
        n_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.2,
        pooling: str = "mean",
        max_len: int = 150,
        learnable_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.pooling = pooling
        self.input_projection = nn.Linear(channels, d_model)
        # The projection maps 8 fNIRS channels into a richer token vector so
        # attention has enough dimensions to compare timesteps.
        if learnable_positional_encoding:
            self.positional_encoding = nn.Parameter(torch.zeros(1, max_len + int(pooling == "cls"), d_model))
        else:
            self.positional_encoding = SinusoidalPositionalEncoding(d_model, max_len + int(pooling == "cls"))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model)) if pooling == "cls" else None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        # Self-attention lets every timestep attend to every other timestep in
        # the 30-second window, which is useful when workload evidence is spread
        # across the hemodynamic response rather than localized at one instant.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),  # important regularization for small biomedical datasets
            nn.Linear(d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return logits for ``x`` shaped ``[B,T,C]``."""

        x = self.input_projection(x)  # [B,150,8] -> [B,150,d_model]
        if self.cls_token is not None:
            cls = self.cls_token.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)  # [B,151,d_model]
        if isinstance(self.positional_encoding, nn.Parameter):
            x = x + self.positional_encoding[:, : x.size(1)]
        else:
            x = self.positional_encoding(x)
        x = self.encoder(x)
        if self.pooling == "cls":
            pooled = x[:, 0]  # use the learned summary token
        elif self.pooling == "mean":
            pooled = x.mean(dim=1)  # average all timestep tokens into one window embedding
        else:
            raise ValueError(f"Unknown pooling mode: {self.pooling}")
        return self.head(pooled)


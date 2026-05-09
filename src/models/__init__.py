"""PyTorch model factory."""

from __future__ import annotations

from typing import Any

from src.models.cnn1d import CNN1D
from src.models.eegnet import EEGNetFNIRS
from src.models.mlp import FnIRSMLP
from src.models.transformer import FnIRSTransformer


def build_model(model_name: str, num_classes: int, model_config: dict[str, Any] | None = None):
    """Instantiate a model by name."""

    cfg = model_config or {}
    model_name = model_name.lower()
    if model_name == "mlp":
        return FnIRSMLP(num_classes=num_classes, **cfg)
    if model_name == "cnn1d":
        return CNN1D(num_classes=num_classes, **cfg)
    if model_name == "eegnet":
        return EEGNetFNIRS(num_classes=num_classes, **cfg)
    if model_name == "transformer":
        return FnIRSTransformer(num_classes=num_classes, **cfg)
    raise ValueError(f"Unknown model_name: {model_name}")


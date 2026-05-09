"""Early stopping for validation metrics."""

from __future__ import annotations


class EarlyStopping:
    """Track a validation quantity and decide when training should stop."""

    def __init__(self, patience: int = 12, mode: str = "max", min_delta: float = 0.0) -> None:
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best: float | None = None
        self.num_bad_epochs = 0

    def step(self, value: float) -> bool:
        """Update state and return true when training should stop."""

        if self.best is None:
            self.best = value
            return False
        improved = value > self.best + self.min_delta if self.mode == "max" else value < self.best - self.min_delta
        if improved:
            self.best = value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        return self.num_bad_epochs >= self.patience


"""Handcrafted summary features for sklearn baselines."""

from __future__ import annotations

import numpy as np


def extract_handcrafted_features(X: np.ndarray, include_intercept: bool = False) -> np.ndarray:
    """Convert windows ``[N,T,C]`` into statistical features.

    For each fNIRS channel we compute mean, standard deviation, min, max, and
    a linear slope over time. This gives a strong, interpretable classical
    baseline while respecting the same leakage-safe subject splits.
    """

    if X.ndim != 3:
        raise ValueError(f"Expected X [N,T,C], got {X.shape}")
    n, t, c = X.shape
    means = X.mean(axis=1)
    stds = X.std(axis=1)
    mins = X.min(axis=1)
    maxs = X.max(axis=1)

    time = np.arange(t, dtype=np.float32)
    centered_time = time - time.mean()
    denom = np.sum(centered_time**2)
    centered_x = X - X.mean(axis=1, keepdims=True)
    slopes = np.sum(centered_x * centered_time[None, :, None], axis=1) / denom
    parts = [means, stds, mins, maxs, slopes]
    if include_intercept:
        intercepts = means - slopes * time.mean()
        parts.append(intercepts)
    return np.concatenate(parts, axis=1).astype(np.float32)


def handcrafted_feature_names(channel_names: list[str], include_intercept: bool = False) -> list[str]:
    """Return feature names matching ``extract_handcrafted_features`` order."""

    stats = ["mean", "std", "min", "max", "slope"]
    if include_intercept:
        stats.append("intercept")
    return [f"{channel}_{stat}" for stat in stats for channel in channel_names]


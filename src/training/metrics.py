"""Metrics for fold-level and summary evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int] | None = None) -> dict[str, object]:
    """Compute scalar metrics plus confusion matrix and text report."""

    average = "binary" if len(np.unique(y_true)) <= 2 and set(np.unique(y_true)).issubset({0, 1}) else "macro"
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(y_true, y_pred, labels=labels, zero_division=0),
    }


def per_subject_accuracy(y_true: np.ndarray, y_pred: np.ndarray, subject_ids: np.ndarray) -> pd.DataFrame:
    """Compute accuracy separately for each held-out subject."""

    rows = []
    for subject in sorted(np.unique(subject_ids.astype(str))):
        mask = subject_ids.astype(str) == subject
        rows.append(
            {
                "subject_id": subject,
                "n_samples": int(mask.sum()),
                "accuracy": accuracy_score(y_true[mask], y_pred[mask]),
                "balanced_accuracy": balanced_accuracy_score(y_true[mask], y_pred[mask]),
            }
        )
    return pd.DataFrame(rows)


def summarize_fold_results(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean/std summary for standard metrics across folds."""

    metric_cols = [c for c in ["accuracy", "balanced_accuracy", "precision", "recall", "f1"] if c in df.columns]
    rows = []
    for col in metric_cols:
        rows.append({"metric": col, "mean": df[col].mean(), "std": df[col].std(ddof=1), "n": len(df)})
    return pd.DataFrame(rows)


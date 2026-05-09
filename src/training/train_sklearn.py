"""Sklearn baseline training under leakage-safe splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.splits import Split
from src.features.handcrafted import extract_handcrafted_features
from src.training.metrics import classification_metrics, summarize_fold_results
from src.utils.io import save_dataframe
from src.visualization.plots import plot_confusion_matrix


def build_sklearn_models(seed: int) -> dict[str, object]:
    """Create classical baselines with sensible exam-project defaults."""

    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)),
            ]
        ),
        "random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1),
    }


def run_sklearn_splits(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    splits: list[Split],
    config: dict[str, Any],
    protocol: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train Logistic Regression and Random Forest on handcrafted features."""

    seed = int(config.get("random_seed", 42))
    results_dir = Path(config.get("results_dir", "results"))
    labels = list(range(int(config.get("num_classes", len(np.unique(y))))))
    rows: list[dict[str, object]] = []
    all_preds: dict[str, list[np.ndarray]] = {}
    all_true: list[np.ndarray] = []

    for split in splits:
        print(f"\n=== sklearn {protocol}: {split.fold_id} ===")
        X_train = extract_handcrafted_features(X[split.train_idx])
        X_test = extract_handcrafted_features(X[split.test_idx])
        y_train = y[split.train_idx]
        y_test = y[split.test_idx]
        all_true.append(y_test)
        for name, model in build_sklearn_models(seed).items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            all_preds.setdefault(name, []).append(pred)
            metrics = classification_metrics(y_test, pred, labels=labels)
            row = {k: v for k, v in metrics.items() if k not in {"confusion_matrix", "classification_report"}}
            row.update({"model_name": name, "fold_id": split.fold_id, "test_subjects": "|".join(split.test_subjects), "n_test": len(y_test)})
            rows.append(row)

    fold_df = pd.DataFrame(rows)
    save_dataframe(fold_df, results_dir / "metrics" / f"{protocol}_sklearn_fold_results.csv")
    summaries = []
    y_true_all = np.concatenate(all_true)
    for name, preds in all_preds.items():
        model_df = fold_df[fold_df["model_name"] == name]
        summary = summarize_fold_results(model_df)
        summary.insert(0, "model_name", name)
        summaries.append(summary)
        plot_confusion_matrix(y_true_all, np.concatenate(preds), labels=labels, output_path=results_dir / "figures" / f"confusion_matrix_{protocol}_{name}.png")
    summary_df = pd.concat(summaries, ignore_index=True)
    save_dataframe(summary_df, results_dir / "metrics" / "sklearn_baselines_summary.csv")
    return fold_df, summary_df


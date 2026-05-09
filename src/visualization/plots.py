"""Matplotlib plotting utilities for reports and exam figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from src.utils.io import ensure_dir


def _savefig(path: str | Path) -> None:
    """Save the current figure tightly and close it."""

    path = Path(path)
    ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def plot_training_curves(history: pd.DataFrame, output_path: str | Path) -> None:
    """Plot loss and accuracy curves from the PyTorch training loop."""

    if history.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(history["epoch"], history["train_accuracy"], label="train accuracy")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="validation accuracy")
    axes[1].plot(history["epoch"], history["val_balanced_accuracy"], label="validation balanced accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    _savefig(output_path)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int], output_path: str | Path) -> None:
    """Save a confusion matrix heatmap."""

    display_labels = ["low\n0-back", "high\n2-back"] if labels == [0, 1] else [str(x) for x in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=display_labels).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Confusion matrix")
    _savefig(output_path)


def plot_accuracy_histogram(values: list[float] | np.ndarray, output_path: str | Path, title: str = "Test accuracy distribution") -> None:
    """Plot histogram of fold or subject accuracies."""

    plt.figure(figsize=(6, 4))
    plt.hist(values, bins=min(12, max(3, len(values))), edgecolor="black", alpha=0.8)
    plt.xlabel("Accuracy")
    plt.ylabel("Count")
    plt.title(title)
    plt.grid(alpha=0.25)
    _savefig(output_path)


def plot_comparative_accuracy_barplot(summary_csvs: list[str | Path], output_path: str | Path) -> None:
    """Create a compact comparison chart from summary CSV files."""

    rows = []
    for path in summary_csvs:
        path = Path(path)
        if not path.exists():
            continue
        df = pd.read_csv(path)
        metric_df = df[df["metric"] == "balanced_accuracy"] if "metric" in df.columns else df
        if metric_df.empty:
            continue
        name = path.stem.replace("_summary", "")
        rows.append({"model": name, "mean": float(metric_df["mean"].iloc[0]), "std": float(metric_df["std"].fillna(0).iloc[0])})
    if not rows:
        print("No summary files found for comparative plot.")
        return
    comp = pd.DataFrame(rows).sort_values("mean", ascending=False)
    plt.figure(figsize=(8, 4))
    plt.bar(comp["model"], comp["mean"], yerr=comp["std"], capsize=4)
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Balanced accuracy")
    plt.title("Model comparison")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25)
    _savefig(output_path)


def plot_per_subject_barplot(per_subject_csv: str | Path, output_path: str | Path) -> None:
    """Plot per-subject accuracy bars."""

    df = pd.read_csv(per_subject_csv)
    if df.empty:
        return
    df = df.sort_values("accuracy")
    plt.figure(figsize=(max(8, 0.25 * len(df)), 4))
    plt.bar(df["subject_id"], df["accuracy"])
    plt.xticks(rotation=90)
    plt.ylabel("Accuracy")
    plt.title("Per-subject test accuracy")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.25)
    _savefig(output_path)


"""Create aggregate report figures from saved metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from _bootstrap import add_project_root

add_project_root()

from src.visualization.plots import plot_accuracy_histogram, plot_comparative_accuracy_barplot, plot_per_subject_barplot


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    metrics_dir = args.results_dir / "metrics"
    figures_dir = args.results_dir / "figures"
    summary_files = list(metrics_dir.glob("*_summary.csv"))
    plot_comparative_accuracy_barplot(summary_files, figures_dir / "comparative_accuracy_histogram.png")
    for csv_path in metrics_dir.glob("*_subject_results.csv"):
        df = pd.read_csv(csv_path)
        if "accuracy" in df.columns:
            plot_accuracy_histogram(df["accuracy"].to_numpy(), figures_dir / f"accuracy_histogram_{csv_path.stem}.png")
    for csv_path in metrics_dir.glob("per_subject_accuracy_*.csv"):
        plot_per_subject_barplot(csv_path, figures_dir / f"per_subject_accuracy_barplot_{csv_path.stem}.png")


if __name__ == "__main__":
    main()


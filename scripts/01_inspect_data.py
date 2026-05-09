"""Inspect extracted fNIRS CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_root

add_project_root()

from src.data.inspect_dataset import inspect_dataset
from src.utils.io import save_dataframe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--output", type=Path, default=Path("results/metrics/dataset_inspection.csv"))
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    summary = inspect_dataset(args.data_dir, max_files=args.max_files)
    save_dataframe(summary, args.output)


if __name__ == "__main__":
    main()


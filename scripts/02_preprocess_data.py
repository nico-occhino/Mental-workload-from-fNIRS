"""Preprocess CSV timesteps into NumPy window arrays."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_root

add_project_root()

from src.data.preprocess import preprocess_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--malformed", choices=["skip", "truncate", "pad", "error"], default="skip")
    args = parser.parse_args()
    preprocess_dataset(args.data_dir, args.output_dir, task=args.task, malformed=args.malformed, max_subjects=args.max_subjects)


if __name__ == "__main__":
    main()


"""Small top-level CLI dispatch for common project actions."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data.dataset import load_processed_arrays
from src.data.extract_zip import extract_zip
from src.data.inspect_dataset import inspect_dataset
from src.data.preprocess import preprocess_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="fNIRS workload classification pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    p_extract = sub.add_parser("extract")
    p_extract.add_argument("--zip-path", type=Path, default=Path("data/raw/size_30sec_150ts_stride_03ts.zip"))
    p_extract.add_argument("--output-dir", type=Path, default=Path("data/extracted"))
    p_inspect = sub.add_parser("inspect")
    p_inspect.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    p_pre = sub.add_parser("preprocess")
    p_pre.add_argument("--data-dir", type=Path, default=Path("data/extracted"))
    p_pre.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    p_pre.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p_info = sub.add_parser("info")
    p_info.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    p_info.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    args = parser.parse_args()
    if args.command == "extract":
        extract_zip(args.zip_path, args.output_dir)
    elif args.command == "inspect":
        inspect_dataset(args.data_dir)
    elif args.command == "preprocess":
        preprocess_dataset(args.data_dir, args.output_dir, args.task)
    elif args.command == "info":
        X, y, subject_ids, _ = load_processed_arrays(args.processed_dir, args.task)
        print(f"X={X.shape}, y={y.shape}, subjects={len(set(subject_ids))}, labels={sorted(set(y.tolist()))}")


if __name__ == "__main__":
    main()


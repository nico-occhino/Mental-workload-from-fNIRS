"""Extract the fNIRS2MW zip archive."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_root

add_project_root()

from src.data.extract_zip import extract_zip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip-path", type=Path, default=Path("data/raw/size_30sec_150ts_stride_03ts.zip"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/extracted"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    extract_zip(args.zip_path, args.output_dir, overwrite=args.overwrite)


if __name__ == "__main__":
    main()


"""Dataset inspection utilities for CSV-based fNIRS windows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

FEATURE_COLUMNS = [
    "AB_I_O",
    "AB_PHI_O",
    "AB_I_DO",
    "AB_PHI_DO",
    "CD_I_O",
    "CD_PHI_O",
    "CD_I_DO",
    "CD_PHI_DO",
]
REQUIRED_COLUMNS = ["chunk", "label", *FEATURE_COLUMNS]


def find_csv_files(data_dir: str | Path) -> list[Path]:
    """Find subject CSV files recursively without assuming consecutive IDs."""

    data_dir = Path(data_dir)
    return sorted(p for p in data_dir.rglob("sub_*.csv") if p.is_file())


def inspect_dataset(data_dir: str | Path, max_files: int | None = None) -> pd.DataFrame:
    """Summarize CSV files, labels, chunk sizes, and column validity."""

    rows: list[dict[str, object]] = []
    csv_files = find_csv_files(data_dir)
    if max_files is not None:
        csv_files = csv_files[:max_files]
    if not csv_files:
        raise FileNotFoundError(f"No sub_*.csv files found under {data_dir}")

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        chunk_sizes = df.groupby("chunk").size() if "chunk" in df.columns else pd.Series(dtype=int)
        labels = sorted(df["label"].dropna().unique().tolist()) if "label" in df.columns else []
        rows.append(
            {
                "subject_id": csv_path.stem,
                "path": str(csv_path),
                "rows": len(df),
                "chunks": int(df["chunk"].nunique()) if "chunk" in df.columns else 0,
                "labels": labels,
                "missing_columns": missing,
                "min_chunk_rows": int(chunk_sizes.min()) if len(chunk_sizes) else None,
                "max_chunk_rows": int(chunk_sizes.max()) if len(chunk_sizes) else None,
                "valid_150_chunks": int((chunk_sizes == 150).sum()) if len(chunk_sizes) else 0,
            }
        )

    summary = pd.DataFrame(rows)
    print(f"Found {len(summary)} subject CSV files.")
    print(summary[["subject_id", "rows", "chunks", "labels", "valid_150_chunks"]].head(20))
    return summary


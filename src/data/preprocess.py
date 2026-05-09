"""Convert timestep CSV files into chunk/window arrays."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.inspect_dataset import FEATURE_COLUMNS, REQUIRED_COLUMNS, find_csv_files
from src.utils.io import ensure_dir, save_json


def _validate_columns(df: pd.DataFrame, csv_path: Path) -> bool:
    """Return true if all required columns are present."""

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        warnings.warn(f"Skipping {csv_path.name}: missing columns {missing}", RuntimeWarning)
        return False
    return True


def load_subject_windows(
    csv_path: str | Path,
    expected_timesteps: int = 150,
    malformed: str = "skip",
) -> tuple[list[np.ndarray], list[int], list[str], list[object]]:
    """Load one subject CSV and convert valid chunks into ``[T, C]`` samples.

    Each CSV row is one timestep. Rows sharing a ``chunk`` value form one
    30-second window. The subject identifier is the filename stem, so missing
    numeric IDs never matter.
    """

    csv_path = Path(csv_path)
    subject_id = csv_path.stem
    df = pd.read_csv(csv_path)
    if not _validate_columns(df, csv_path):
        return [], [], [], []

    windows: list[np.ndarray] = []
    labels: list[int] = []
    subjects: list[str] = []
    chunks: list[object] = []

    # Pandas preserves row order inside each group when sort=False. That is
    # exactly what we want: the CSV order is the time order of the signal.
    for chunk_id, group in df.groupby("chunk", sort=False):
        if len(group) != expected_timesteps:
            msg = f"{subject_id} chunk {chunk_id}: expected {expected_timesteps} rows, found {len(group)}"
            if malformed == "skip":
                warnings.warn(f"Skipping malformed chunk: {msg}", RuntimeWarning)
                continue
            if malformed == "truncate" and len(group) > expected_timesteps:
                group = group.iloc[:expected_timesteps]
            elif malformed == "pad" and len(group) < expected_timesteps:
                pad_count = expected_timesteps - len(group)
                pad = pd.DataFrame([group.iloc[-1].to_dict()] * pad_count)
                group = pd.concat([group, pad], ignore_index=True)
            else:
                raise ValueError(msg)

        unique_labels = group["label"].dropna().unique()
        if len(unique_labels) != 1:
            warnings.warn(f"Skipping {subject_id} chunk {chunk_id}: labels are not unique", RuntimeWarning)
            continue

        x = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        if x.shape != (expected_timesteps, len(FEATURE_COLUMNS)):
            warnings.warn(f"Skipping {subject_id} chunk {chunk_id}: bad feature shape {x.shape}", RuntimeWarning)
            continue
        windows.append(x)
        labels.append(int(unique_labels[0]))
        subjects.append(subject_id)
        chunks.append(chunk_id)

    return windows, labels, subjects, chunks


def preprocess_dataset(
    data_dir: str | Path,
    output_dir: str | Path,
    task: str = "binary",
    expected_timesteps: int = 150,
    malformed: str = "skip",
    max_subjects: int | None = None,
) -> dict[str, Path]:
    """Preprocess all subject CSVs and save NumPy arrays plus metadata."""

    output_dir = ensure_dir(output_dir)
    csv_files = find_csv_files(data_dir)
    if max_subjects is not None:
        csv_files = csv_files[:max_subjects]
    if not csv_files:
        raise FileNotFoundError(f"No sub_*.csv files found under {data_dir}")

    all_x: list[np.ndarray] = []
    all_y_multi: list[int] = []
    all_subjects: list[str] = []
    all_chunks: list[object] = []
    for csv_path in csv_files:
        x, y, subjects, chunks = load_subject_windows(csv_path, expected_timesteps, malformed)
        all_x.extend(x)
        all_y_multi.extend(y)
        all_subjects.extend(subjects)
        all_chunks.extend(chunks)
        print(f"{csv_path.stem}: kept {len(x)} valid windows")

    if not all_x:
        raise RuntimeError("No valid windows were extracted.")

    X = np.stack(all_x).astype(np.float32)
    y_multiclass = np.asarray(all_y_multi, dtype=np.int64)
    subject_ids = np.asarray(all_subjects, dtype=str)
    chunk_ids = np.asarray(all_chunks)

    if X.ndim != 3 or X.shape[1:] != (expected_timesteps, len(FEATURE_COLUMNS)):
        raise ValueError(f"Expected X shape [N,{expected_timesteps},8], got {X.shape}")

    binary = np.full_like(y_multiclass, fill_value=-1)
    binary[y_multiclass == 0] = 0
    binary[y_multiclass == 2] = 1
    binary_mask = np.isin(y_multiclass, [0, 2])
    if task == "binary" and not set(np.unique(binary[binary_mask]).tolist()).issubset({0, 1}):
        raise ValueError("Binary label remapping failed.")

    metadata = pd.DataFrame(
        {
            "sample_index": np.arange(len(X)),
            "subject_id": subject_ids,
            "chunk_id": chunk_ids,
            "original_label": y_multiclass,
            "binary_label": binary,
            "is_binary_sample": binary_mask,
        }
    )

    paths = {
        "X": output_dir / "X.npy",
        "y_binary": output_dir / "y_binary.npy",
        "y_multiclass": output_dir / "y_multiclass.npy",
        "subject_ids": output_dir / "subject_ids.npy",
        "chunk_ids": output_dir / "chunk_ids.npy",
        "metadata": output_dir / "metadata.csv",
        "feature_names": output_dir / "feature_names.json",
    }
    np.save(paths["X"], X)
    np.save(paths["y_binary"], binary)
    np.save(paths["y_multiclass"], y_multiclass)
    np.save(paths["subject_ids"], subject_ids)
    np.save(paths["chunk_ids"], chunk_ids)
    metadata.to_csv(paths["metadata"], index=False)
    save_json(FEATURE_COLUMNS, paths["feature_names"])
    print(f"Saved {len(X)} windows to {output_dir}")
    print(f"Binary samples available: {int(binary_mask.sum())}")
    return paths


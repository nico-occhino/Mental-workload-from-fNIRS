"""Leakage-safe subject-level splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

from src.utils.io import ensure_dir


@dataclass(frozen=True)
class Split:
    """One leakage-safe split represented by sample indices."""

    fold_id: str
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    train_subjects: list[str]
    val_subjects: list[str]
    test_subjects: list[str]


def _indices_for_subjects(subject_ids: np.ndarray, selected_subjects: list[str] | np.ndarray) -> np.ndarray:
    """Return sample indices whose subject is in ``selected_subjects``."""

    return np.flatnonzero(np.isin(subject_ids.astype(str), np.asarray(selected_subjects, dtype=str)))


def validate_subject_disjoint(split: Split, subject_ids: np.ndarray) -> None:
    """Raise if train/val/test share any subject."""

    train = set(subject_ids[split.train_idx].astype(str))
    val = set(subject_ids[split.val_idx].astype(str))
    test = set(subject_ids[split.test_idx].astype(str))
    if train & test:
        raise ValueError(f"Leakage: train/test overlap in {split.fold_id}: {sorted(train & test)}")
    if train & val:
        raise ValueError(f"Leakage: train/val overlap in {split.fold_id}: {sorted(train & val)}")
    if val & test:
        raise ValueError(f"Leakage: val/test overlap in {split.fold_id}: {sorted(val & test)}")


def split_train_val_subjects(
    train_val_subjects: np.ndarray,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[str], list[str]]:
    """Split a subject list into train and validation subject lists."""

    train_val_subjects = np.asarray(sorted(train_val_subjects.astype(str)))
    if len(train_val_subjects) < 2:
        raise ValueError("Need at least two non-test subjects to create train/validation splits.")
    val_count = max(1, int(round(len(train_val_subjects) * val_size)))
    val_count = min(val_count, len(train_val_subjects) - 1)
    train_subjects, val_subjects = train_test_split(
        train_val_subjects,
        test_size=val_count,
        random_state=random_state,
        shuffle=True,
    )
    return sorted(train_subjects.tolist()), sorted(val_subjects.tolist())


def make_loso_splits(
    subject_ids: np.ndarray,
    val_size: float = 0.2,
    random_state: int = 42,
    max_folds: int | None = None,
) -> list[Split]:
    """Create Leave-One-Subject-Out splits with subject-level validation."""

    unique_subjects = np.asarray(sorted(np.unique(subject_ids.astype(str))))
    if max_folds is not None:
        unique_subjects = unique_subjects[:max_folds]
    splits: list[Split] = []
    for i, test_subject in enumerate(unique_subjects):
        train_val_subjects = np.asarray([s for s in np.unique(subject_ids.astype(str)) if s != test_subject])
        train_subjects, val_subjects = split_train_val_subjects(train_val_subjects, val_size, random_state + i)
        split = Split(
            fold_id=f"loso_{test_subject}",
            train_idx=_indices_for_subjects(subject_ids, train_subjects),
            val_idx=_indices_for_subjects(subject_ids, val_subjects),
            test_idx=_indices_for_subjects(subject_ids, [test_subject]),
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=[str(test_subject)],
        )
        validate_subject_disjoint(split, subject_ids)
        splits.append(split)
    return splits


def make_groupkfold_splits(
    subject_ids: np.ndarray,
    n_splits: int = 5,
    val_size: float = 0.2,
    random_state: int = 42,
    max_folds: int | None = None,
) -> list[Split]:
    """Create GroupKFold splits and then split train subjects into train/val."""

    groups = subject_ids.astype(str)
    dummy_X = np.zeros(len(groups))
    dummy_y = np.zeros(len(groups))
    gkf = GroupKFold(n_splits=n_splits)
    splits: list[Split] = []
    for fold_idx, (train_val_idx, test_idx) in enumerate(gkf.split(dummy_X, dummy_y, groups=groups)):
        if max_folds is not None and fold_idx >= max_folds:
            break
        test_subjects = sorted(np.unique(groups[test_idx]).tolist())
        train_val_subjects = np.unique(groups[train_val_idx])
        train_subjects, val_subjects = split_train_val_subjects(train_val_subjects, val_size, random_state + fold_idx)
        split = Split(
            fold_id=f"groupkfold_{fold_idx}",
            train_idx=_indices_for_subjects(groups, train_subjects),
            val_idx=_indices_for_subjects(groups, val_subjects),
            test_idx=_indices_for_subjects(groups, test_subjects),
            train_subjects=train_subjects,
            val_subjects=val_subjects,
            test_subjects=test_subjects,
        )
        validate_subject_disjoint(split, groups)
        splits.append(split)
    return splits


def save_split_assignments(splits: list[Split], subject_ids: np.ndarray, output_path: str | Path) -> None:
    """Save one row per sample and split membership for reproducibility."""

    rows: list[dict[str, object]] = []
    subject_ids = subject_ids.astype(str)
    for split in splits:
        for part, indices in [("train", split.train_idx), ("val", split.val_idx), ("test", split.test_idx)]:
            for idx in indices:
                rows.append({"fold_id": split.fold_id, "sample_index": int(idx), "subject_id": subject_ids[idx], "split": part})
        rows.append(
            {
                "fold_id": split.fold_id,
                "sample_index": -1,
                "subject_id": "|".join(split.test_subjects),
                "split": "held_out_subjects",
            }
        )
    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    pd.DataFrame(rows).to_csv(output_path, index=False)


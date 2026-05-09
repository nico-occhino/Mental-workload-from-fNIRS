"""Train sklearn baselines with leakage-safe protocols."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_root

add_project_root()

from src.data.dataset import load_processed_arrays
from src.data.splits import make_groupkfold_splits, make_loso_splits, save_split_assignments
from src.training.train_sklearn import run_sklearn_splits
from src.utils.config import load_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/binary_sklearn.yaml"))
    parser.add_argument("--protocol", choices=["loso", "groupkfold"], default=None)
    parser.add_argument("--n-splits", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    protocol = args.protocol or cfg.get("protocol", "loso")
    set_seed(int(cfg.get("random_seed", 42)))
    X, y, subject_ids, _ = load_processed_arrays(cfg.get("processed_dir", "data/processed"), task=cfg.get("task", "binary"))
    if protocol == "loso":
        splits = make_loso_splits(subject_ids, cfg.get("val_size", 0.2), cfg.get("random_seed", 42), cfg.get("max_folds") if cfg.get("debug") else None)
    else:
        splits = make_groupkfold_splits(subject_ids, args.n_splits or cfg.get("n_splits", 5), cfg.get("val_size", 0.2), cfg.get("random_seed", 42), cfg.get("max_folds") if cfg.get("debug") else None)
    save_split_assignments(splits, subject_ids, Path(cfg.get("results_dir", "results")) / "metrics" / f"splits_{protocol}_sklearn.csv")
    run_sklearn_splits(X, y, subject_ids, splits, cfg, protocol)


if __name__ == "__main__":
    main()


"""Train one PyTorch deep model with LOSO or GroupKFold."""

from __future__ import annotations

import argparse
from pathlib import Path

from _bootstrap import add_project_root

add_project_root()

from src.data.dataset import load_processed_arrays
from src.data.splits import make_groupkfold_splits, make_loso_splits, save_split_assignments
from src.training.train_torch import run_torch_splits
from src.utils.config import load_config
from src.utils.seed import set_seed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/binary_transformer.yaml"))
    parser.add_argument("--protocol", choices=["loso", "groupkfold"], default=None)
    parser.add_argument("--model", choices=["mlp", "cnn1d", "eegnet", "transformer"], default=None)
    parser.add_argument("--n-splits", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    model_name = args.model or cfg.get("model_name", "transformer")
    protocol = args.protocol or cfg.get("protocol", "loso")
    set_seed(int(cfg.get("random_seed", 42)))
    X, y, subject_ids, _ = load_processed_arrays(cfg.get("processed_dir", "data/processed"), task=cfg.get("task", "binary"))
    if protocol == "loso":
        splits = make_loso_splits(subject_ids, cfg.get("val_size", 0.2), cfg.get("random_seed", 42), cfg.get("max_folds") if cfg.get("debug") else None)
    else:
        splits = make_groupkfold_splits(subject_ids, args.n_splits or cfg.get("n_splits", 5), cfg.get("val_size", 0.2), cfg.get("random_seed", 42), cfg.get("max_folds") if cfg.get("debug") else None)
    save_split_assignments(splits, subject_ids, Path(cfg.get("results_dir", "results")) / "metrics" / f"splits_{protocol}_{model_name}.csv")
    run_torch_splits(X, y, subject_ids, splits, cfg, protocol, model_name)


if __name__ == "__main__":
    main()


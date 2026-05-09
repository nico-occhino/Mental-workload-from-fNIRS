"""PyTorch training loop and leakage-safe fold runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import FnIRSWindowDataset, compute_train_normalization
from src.data.splits import Split
from src.models import build_model
from src.training.early_stopping import EarlyStopping
from src.training.evaluate import evaluate_loss, predict_torch
from src.training.metrics import classification_metrics, per_subject_accuracy, summarize_fold_results
from src.utils.io import ensure_dir, save_dataframe
from src.visualization.plots import plot_accuracy_histogram, plot_confusion_matrix, plot_per_subject_barplot, plot_training_curves


def _worker_init_fn(worker_id: int) -> None:
    """Seed dataloader workers deterministically."""

    np.random.seed(torch.initial_seed() % 2**32)


def train_one_fold(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    checkpoint_path: Path,
    gradient_clip: float | None = 1.0,
) -> pd.DataFrame:
    """Train one model on one fold and save the best checkpoint.

    Validation balanced accuracy is the default selection criterion because
    workload labels can be imbalanced, especially after subject-level splitting.
    """

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=max(2, patience // 3), factor=0.5)
    stopper = EarlyStopping(patience=patience, mode="max")
    history: list[dict[str, float]] = []
    best_score = -float("inf")
    ensure_dir(checkpoint_path.parent)

    model.to(device)
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        for x, y, _ in tqdm(train_loader, desc=f"epoch {epoch}", leave=False):
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            if gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            train_loss += loss.item() * len(y)
            train_correct += (logits.argmax(dim=1) == y).sum().item()
            train_total += len(y)

        val_loss, val_acc = evaluate_loss(model, val_loader, criterion, device)
        y_val, pred_val, _ = predict_torch(model, val_loader, device)
        val_bal_acc = balanced_accuracy_score(y_val, pred_val)
        train_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)
        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "val_balanced_accuracy": val_bal_acc,
                "learning_rate": lr,
            }
        )
        scheduler.step(val_bal_acc)
        if val_bal_acc > best_score:
            best_score = val_bal_acc
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "val_balanced_accuracy": val_bal_acc}, checkpoint_path)
        if stopper.step(val_bal_acc):
            print(f"Early stopping at epoch {epoch}; best val balanced accuracy={best_score:.3f}")
            break
    return pd.DataFrame(history)


def run_torch_splits(
    X: np.ndarray,
    y: np.ndarray,
    subject_ids: np.ndarray,
    splits: list[Split],
    config: dict[str, Any],
    protocol: str,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train/evaluate a PyTorch model for all supplied leakage-safe splits."""

    seed = int(config.get("random_seed", 42))
    num_classes = int(config.get("num_classes", len(np.unique(y))))
    batch_size = int(config.get("batch_size", 64))
    num_workers = int(config.get("num_workers", 0))
    epochs = int(config.get("epochs", 80))
    lr = float(config.get("learning_rate", 3e-4))
    weight_decay = float(config.get("weight_decay", 1e-4))
    patience = int(config.get("early_stopping", {}).get("patience", 12))
    results_dir = Path(config.get("results_dir", "results"))
    labels = list(range(num_classes))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    ensure_dir(results_dir / "metrics")
    ensure_dir(results_dir / "logs")
    ensure_dir(results_dir / "figures")
    ensure_dir(results_dir / "checkpoints")

    fold_rows: list[dict[str, object]] = []
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    all_subjects: list[np.ndarray] = []

    for split in splits:
        print(f"\n=== {protocol} {model_name}: {split.fold_id} ===")
        mean, std = compute_train_normalization(X[split.train_idx])
        np.savez(results_dir / "metrics" / f"normalization_{protocol}_{model_name}_{split.fold_id}.npz", mean=mean, std=std)

        train_ds = FnIRSWindowDataset(X[split.train_idx], y[split.train_idx], subject_ids[split.train_idx], mean, std)
        val_ds = FnIRSWindowDataset(X[split.val_idx], y[split.val_idx], subject_ids[split.val_idx], mean, std)
        test_ds = FnIRSWindowDataset(X[split.test_idx], y[split.test_idx], subject_ids[split.test_idx], mean, std)
        generator = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, worker_init_fn=_worker_init_fn, generator=generator)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        model = build_model(model_name, num_classes=num_classes, model_config=config.get("model", {}))
        ckpt_path = results_dir / "checkpoints" / f"{protocol}_{model_name}_{split.fold_id}.pt"
        history = train_one_fold(model, train_loader, val_loader, device, epochs, lr, weight_decay, patience, ckpt_path, config.get("gradient_clip", 1.0))
        save_dataframe(history, results_dir / "logs" / f"history_{protocol}_{model_name}_{split.fold_id}.csv")
        plot_training_curves(history, results_dir / "figures" / f"training_curves_{protocol}_{model_name}_{split.fold_id}.png")

        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        y_true, y_pred, test_subjects = predict_torch(model, test_loader, device)
        metrics = classification_metrics(y_true, y_pred, labels=labels)
        row = {k: v for k, v in metrics.items() if k not in {"confusion_matrix", "classification_report"}}
        row.update({"fold_id": split.fold_id, "test_subjects": "|".join(split.test_subjects), "n_test": len(y_true)})
        fold_rows.append(row)
        (results_dir / "metrics" / f"classification_report_{protocol}_{model_name}_{split.fold_id}.txt").write_text(str(metrics["classification_report"]), encoding="utf-8")
        all_true.append(y_true)
        all_pred.append(y_pred)
        all_subjects.append(test_subjects)

    fold_df = pd.DataFrame(fold_rows)
    summary_df = summarize_fold_results(fold_df)
    summary_with_model = summary_df.copy()
    summary_with_model.insert(0, "protocol", protocol)
    summary_with_model.insert(0, "model_name", model_name)
    prefix = "subject_results" if protocol == "loso" else "fold_results"
    save_dataframe(fold_df, results_dir / "metrics" / f"{protocol}_{model_name}_{prefix}.csv")
    save_dataframe(summary_df, results_dir / "metrics" / f"{protocol}_{model_name}_summary.csv")
    deep_summary_path = results_dir / "metrics" / "deep_models_summary.csv"
    if deep_summary_path.exists():
        existing = pd.read_csv(deep_summary_path)
        existing = existing[~((existing["model_name"] == model_name) & (existing["protocol"] == protocol))]
        summary_with_model = pd.concat([existing, summary_with_model], ignore_index=True)
    save_dataframe(summary_with_model, deep_summary_path)
    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)
    subj_all = np.concatenate(all_subjects)
    plot_confusion_matrix(y_true_all, y_pred_all, labels=labels, output_path=results_dir / "figures" / f"confusion_matrix_{protocol}_{model_name}.png")
    plot_accuracy_histogram(fold_df["accuracy"].to_numpy(), results_dir / "figures" / f"accuracy_histogram_{protocol}_{model_name}.png")
    per_subject_path = results_dir / "metrics" / f"per_subject_accuracy_{protocol}_{model_name}.csv"
    save_dataframe(per_subject_accuracy(y_true_all, y_pred_all, subj_all), per_subject_path)
    plot_per_subject_barplot(per_subject_path, results_dir / "figures" / f"per_subject_accuracy_barplot_{model_name}.png")
    return fold_df, summary_df

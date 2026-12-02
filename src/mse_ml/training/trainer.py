"""Hand-written PyTorch training loop with early stopping, checkpoints, and TensorBoard."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter


class TargetStandardizer:
    """Fold-local target z-score standardizer (fit strictly on training fold)."""

    def __init__(self) -> None:
        self.mean: float = 0.0
        self.std: float = 1.0

    def fit(self, y_train: np.ndarray) -> TargetStandardizer:
        arr = np.asarray(y_train, dtype=np.float64)
        self.mean = float(np.mean(arr))
        std = float(np.std(arr))
        self.std = std if std > 1e-8 else 1.0
        return self

    def transform_tensor(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.mean) / self.std

    def inverse_transform_array(self, y_norm: np.ndarray) -> np.ndarray:
        return y_norm * self.std + self.mean


class TabularTensorDataset(Dataset):
    """Custom PyTorch Dataset wrapping scaled tabular feature tensors and targets."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.x = torch.tensor(np.asarray(features, dtype=np.float32), dtype=torch.float32)
        self.y = torch.tensor(np.asarray(targets, dtype=np.float32), dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.size(0))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


@dataclass
class TrainingConfig:
    """Hyperparameters for the manual PyTorch training loop."""

    epochs: int = 120
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 2.0
    patience: int = 20
    min_delta: float = 1e-4
    lr_factor: float = 0.5
    lr_patience: int = 6
    min_lr: float = 1e-5
    loss_fn: str = "huber"
    num_workers: int = 0
    log_every: int = 20


@dataclass
class FoldTrainResult:
    """Per-fold training telemetry, best checkpoint path, and validation predictions."""

    fold: int
    best_epoch: int
    best_val_mae: float
    best_val_rmse: float
    best_val_r2: float
    train_losses: list[float]
    val_losses: list[float]
    val_maes: list[float]
    lrs: list[float]
    val_preds: np.ndarray
    checkpoint_path: Path
    elapsed_sec: float


def _build_loss_fn(name: str) -> nn.Module:
    key = name.lower()
    if key == "huber":
        return nn.HuberLoss(delta=1.0)
    if key == "l1":
        return nn.L1Loss()
    if key == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss_fn '{name}'. Expected 'huber', 'l1', or 'mse'.")


def _forward_batch(
    model: nn.Module,
    batch: Any,
    device: torch.device,
    is_graph: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_graph:
        batch = batch.to(device)
        preds = model(batch).view(-1)
        targets = batch.y.view(-1).to(dtype=torch.float32)
        return preds, targets
    xb, yb = batch
    xb = xb.to(device)
    yb = yb.to(device, dtype=torch.float32).view(-1)
    preds = model(xb).view(-1)
    return preds, yb


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    target_scaler: TargetStandardizer,
    device: torch.device,
    is_graph: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    preds_norm_list: list[np.ndarray] = []
    targets_raw_list: list[np.ndarray] = []

    for batch in loader:
        preds_norm, targets_raw = _forward_batch(model, batch, device=device, is_graph=is_graph)
        targets_norm = target_scaler.transform_tensor(targets_raw)
        loss = criterion(preds_norm, targets_norm)
        bs = int(targets_raw.size(0))
        total_loss += float(loss.item()) * bs
        total_count += bs
        preds_norm_list.append(preds_norm.detach().cpu().numpy())
        targets_raw_list.append(targets_raw.detach().cpu().numpy())

    mean_loss = total_loss / max(total_count, 1)
    preds_raw = target_scaler.inverse_transform_array(np.concatenate(preds_norm_list, axis=0))
    targets_raw_arr = np.concatenate(targets_raw_list, axis=0)
    return mean_loss, preds_raw, targets_raw_arr


def train_single_fold(
    model: nn.Module,
    train_loader: Any,
    val_loader: Any,
    y_train: np.ndarray,
    cfg: TrainingConfig,
    device: torch.device,
    checkpoint_path: str | Path,
    tb_log_dir: str | Path,
    fold: int,
    is_graph: bool = True,
    model_kwargs: dict[str, Any] | None = None,
    prefix_label: str = "GNN",
) -> FoldTrainResult:
    """Train a single CV fold using a pure manual PyTorch training loop."""
    t0 = time.perf_counter()
    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tb_dir = Path(tb_log_dir)
    tb_dir.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    target_scaler = TargetStandardizer().fit(y_train)
    criterion = _build_loss_fn(cfg.loss_fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.lr_factor,
        patience=cfg.lr_patience,
        min_lr=cfg.min_lr,
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_maes: list[float] = []
    lrs: list[float] = []

    best_val_mae = float("inf")
    best_val_rmse = float("inf")
    best_val_r2 = float("-inf")
    best_epoch = 0
    epochs_no_improve = 0

    writer = SummaryWriter(log_dir=str(tb_dir))
    try:
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            running_loss = 0.0
            n_seen = 0

            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                preds_norm, targets_raw = _forward_batch(model, batch, device=device, is_graph=is_graph)
                targets_norm = target_scaler.transform_tensor(targets_raw)
                loss = criterion(preds_norm, targets_norm)
                loss.backward()
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip_norm)
                optimizer.step()

                bs = int(targets_raw.size(0))
                running_loss += float(loss.item()) * bs
                n_seen += bs

            train_loss = running_loss / max(n_seen, 1)
            val_loss, val_preds, val_targets = _evaluate_loader(
                model=model,
                loader=val_loader,
                criterion=criterion,
                target_scaler=target_scaler,
                device=device,
                is_graph=is_graph,
            )
            val_mae = float(mean_absolute_error(val_targets, val_preds))
            val_rmse = float(root_mean_squared_error(val_targets, val_preds))
            val_r2 = float(r2_score(val_targets, val_preds)) if len(val_targets) > 1 else 0.0

            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step(val_mae)

            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_maes.append(val_mae)
            lrs.append(current_lr)

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("metrics/val_mae", val_mae, epoch)
            writer.add_scalar("metrics/val_rmse", val_rmse, epoch)
            writer.add_scalar("metrics/val_r2", val_r2, epoch)
            writer.add_scalar("lr", current_lr, epoch)

            if val_mae < best_val_mae - cfg.min_delta:
                best_val_mae = val_mae
                best_val_rmse = val_rmse
                best_val_r2 = val_r2
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_val_mae": best_val_mae,
                        "best_val_rmse": best_val_rmse,
                        "best_val_r2": best_val_r2,
                        "target_mean": target_scaler.mean,
                        "target_std": target_scaler.std,
                        "model_kwargs": model_kwargs or {},
                    },
                    ckpt_path,
                )
            else:
                epochs_no_improve += 1

            if cfg.log_every > 0 and (epoch == 1 or epoch % cfg.log_every == 0 or epoch == cfg.epochs):
                print(
                    f"[{prefix_label} Fold {fold}] Epoch {epoch:03d}/{cfg.epochs:03d} | "
                    f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                    f"val_MAE={val_mae:.4f} | lr={current_lr:.2e}",
                    flush=True,
                )

            if epochs_no_improve >= cfg.patience:
                print(
                    f"[{prefix_label} Fold {fold}] Early stopping at epoch {epoch} "
                    f"(best epoch={best_epoch}, best val_MAE={best_val_mae:.4f})",
                    flush=True,
                )
                break
    finally:
        writer.flush()
        writer.close()

    # Reload exact best checkpoint to guarantee OOF predictions match saved weights
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    _, best_val_preds, best_val_targets = _evaluate_loader(
        model=model,
        loader=val_loader,
        criterion=criterion,
        target_scaler=target_scaler,
        device=device,
        is_graph=is_graph,
    )
    final_mae = float(mean_absolute_error(best_val_targets, best_val_preds))
    final_rmse = float(root_mean_squared_error(best_val_targets, best_val_preds))
    final_r2 = float(r2_score(best_val_targets, best_val_preds)) if len(best_val_targets) > 1 else 0.0
    elapsed = time.perf_counter() - t0

    return FoldTrainResult(
        fold=fold,
        best_epoch=int(ckpt["epoch"]),
        best_val_mae=final_mae,
        best_val_rmse=final_rmse,
        best_val_r2=final_r2,
        train_losses=train_losses,
        val_losses=val_losses,
        val_maes=val_maes,
        lrs=lrs,
        val_preds=best_val_preds,
        checkpoint_path=ckpt_path,
        elapsed_sec=float(elapsed),
    )

"""Unified GroupKFold(chemsys) Stage 2 benchmark: Mean, XGBoost, MLP, and 3D Crystal GNN."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader as TorchDataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader

from mse_ml.config import set_global_seed
from mse_ml.graphs import CrystalGraphDataset
from mse_ml.models import CrystalGraphConvNet, TabularResidualMLP
from mse_ml.training.trainer import (
    FoldTrainResult,
    TabularTensorDataset,
    TrainingConfig,
    train_single_fold,
)
from mse_ml.validation.leakage import _make_fold_pipeline


@dataclass
class ModelCVResult:
    """Out-of-fold metrics and per-fold histories for one model on GroupKFold(chemsys)."""

    name: str
    display_name: str
    representation: str
    oof_mae: float
    oof_rmse: float
    oof_r2: float
    fold_maes: list[float]
    fold_rmses: list[float]
    oof_pred: np.ndarray
    elapsed_sec: float
    n_params: int | None = None
    fold_histories: list[FoldTrainResult] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "representation": self.representation,
            "oof_mae": float(self.oof_mae),
            "oof_rmse": float(self.oof_rmse),
            "oof_r2": float(self.oof_r2),
            "fold_mae_mean": float(np.mean(self.fold_maes)),
            "fold_mae_std": float(np.std(self.fold_maes)),
            "fold_maes": [float(v) for v in self.fold_maes],
            "fold_rmses": [float(v) for v in self.fold_rmses],
            "elapsed_sec": float(self.elapsed_sec),
            "n_params": self.n_params,
        }


@dataclass
class Stage2BenchmarkReport:
    """Full comparison report across all models on identical GroupKFold(chemsys) splits."""

    models: dict[str, ModelCVResult]
    y_true: np.ndarray
    n_samples: int
    n_chemsys: int
    n_splits: int
    device: str

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for res in self.models.values():
            rows.append(
                {
                    "model": res.display_name,
                    "input": res.representation,
                    "oof_mae": res.oof_mae,
                    "oof_rmse": res.oof_rmse,
                    "oof_r2": res.oof_r2,
                    "fold_mae_std": float(np.std(res.fold_maes)),
                    "params": res.n_params if res.n_params is not None else "-",
                    "time_s": round(res.elapsed_sec, 2),
                }
            )
        return pd.DataFrame(rows)

    def to_metrics_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_chemsys": self.n_chemsys,
            "n_splits": self.n_splits,
            "device": self.device,
            "models": {k: v.to_summary_dict() for k, v in self.models.items()},
        }


def _build_fold_tabular_arrays(
    X_raw: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit imputer + variance filter + scaler strictly on training fold."""
    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_raw[tr_idx])
    X_va = imputer.transform(X_raw[va_idx])

    vt = VarianceThreshold(threshold=1e-12)
    X_tr = vt.fit_transform(X_tr)
    X_va = vt.transform(X_va)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_va = scaler.transform(X_va)
    return X_tr.astype(np.float32), X_va.astype(np.float32)


def run_stage2_benchmark(
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    graph_dataset: CrystalGraphDataset,
    output_dir: str | Path,
    device: torch.device,
    n_splits: int = 5,
    group_col: str = "chemsys",
    xgb_params: dict[str, Any] | None = None,
    mlp_cfg: dict[str, Any] | None = None,
    gnn_cfg: dict[str, Any] | None = None,
    run_mlp: bool = True,
    seed: int = 42,
) -> Stage2BenchmarkReport:
    """Evaluate Mean, XGBoost(Magpie), PyTorch MLP(Magpie), and 3D CGCNN on identical GroupKFold splits."""
    if not (len(df) == len(X_df) == len(graph_dataset)):
        raise ValueError(
            f"Aligned lengths required, got df={len(df)}, X_df={len(X_df)}, graphs={len(graph_dataset)}"
        )

    out_path = Path(output_dir)
    ckpt_root = out_path / "checkpoints"
    tb_root = out_path / "tb_logs"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    tb_root.mkdir(parents=True, exist_ok=True)

    y_arr = df["target"].to_numpy(dtype=np.float64)
    X_raw = X_df.to_numpy(dtype=np.float64)
    groups = df[group_col].astype(str).to_numpy()
    n_groups = int(len(np.unique(groups)))
    effective_splits = min(int(n_splits), n_groups)
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 unique '{group_col}' groups for GroupKFold, got {n_groups}.")

    gkf = GroupKFold(n_splits=effective_splits)
    splits = list(gkf.split(X_raw, y_arr, groups=groups))
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        assert set(groups[tr_idx]).isdisjoint(set(groups[va_idx])), (
            f"Group leakage detected on fold {fold_idx}!"
        )

    models_out: dict[str, ModelCVResult] = {}

    # 1. Mean Baseline
    t0 = time.perf_counter()
    oof_mean = np.zeros_like(y_arr, dtype=np.float64)
    mean_fold_maes, mean_fold_rmses = [], []
    for tr_idx, va_idx in splits:
        pred = np.full(len(va_idx), float(np.mean(y_arr[tr_idx])), dtype=np.float64)
        oof_mean[va_idx] = pred
        mean_fold_maes.append(float(mean_absolute_error(y_arr[va_idx], pred)))
        mean_fold_rmses.append(float(root_mean_squared_error(y_arr[va_idx], pred)))
    models_out["mean_baseline"] = ModelCVResult(
        name="mean_baseline",
        display_name="Mean Baseline",
        representation="None (Fold Mean)",
        oof_mae=float(mean_absolute_error(y_arr, oof_mean)),
        oof_rmse=float(root_mean_squared_error(y_arr, oof_mean)),
        oof_r2=float(r2_score(y_arr, oof_mean)),
        fold_maes=mean_fold_maes,
        fold_rmses=mean_fold_rmses,
        oof_pred=oof_mean,
        elapsed_sec=time.perf_counter() - t0,
    )

    # 2. Stage 1 Leak-Free XGBoost (Magpie)
    t0 = time.perf_counter()
    oof_xgb = np.zeros_like(y_arr, dtype=np.float64)
    xgb_fold_maes, xgb_fold_rmses = [], []
    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        pipe = _make_fold_pipeline(xgb_params=xgb_params, seed=seed + fold_idx)
        pipe.fit(X_raw[tr_idx], y_arr[tr_idx])
        pred = pipe.predict(X_raw[va_idx])
        oof_xgb[va_idx] = pred
        xgb_fold_maes.append(float(mean_absolute_error(y_arr[va_idx], pred)))
        xgb_fold_rmses.append(float(root_mean_squared_error(y_arr[va_idx], pred)))
    models_out["xgboost_magpie"] = ModelCVResult(
        name="xgboost_magpie",
        display_name="XGBoost (Magpie)",
        representation="Composition (Magpie)",
        oof_mae=float(mean_absolute_error(y_arr, oof_xgb)),
        oof_rmse=float(root_mean_squared_error(y_arr, oof_xgb)),
        oof_r2=float(r2_score(y_arr, oof_xgb)),
        fold_maes=xgb_fold_maes,
        fold_rmses=xgb_fold_rmses,
        oof_pred=oof_xgb,
        elapsed_sec=time.perf_counter() - t0,
    )

    # 3. Hand-Written PyTorch Residual MLP (Magpie)
    if run_mlp:
        m_cfg = dict(mlp_cfg or {})
        mlp_train_cfg = TrainingConfig(
            epochs=int(m_cfg.get("epochs", 80)),
            batch_size=int(m_cfg.get("batch_size", 128)),
            lr=float(m_cfg.get("lr", 1e-3)),
            weight_decay=float(m_cfg.get("weight_decay", 1e-4)),
            grad_clip_norm=float(m_cfg.get("grad_clip_norm", 2.0)),
            patience=int(m_cfg.get("patience", 15)),
            min_delta=float(m_cfg.get("min_delta", 1e-4)),
            lr_factor=float(m_cfg.get("lr_factor", 0.5)),
            lr_patience=int(m_cfg.get("lr_patience", 5)),
            min_lr=float(m_cfg.get("min_lr", 1e-5)),
            loss_fn=str(m_cfg.get("loss_fn", "huber")),
            num_workers=int(m_cfg.get("num_workers", 0)),
            log_every=int(m_cfg.get("log_every", 20)),
        )
        oof_mlp = np.zeros_like(y_arr, dtype=np.float64)
        mlp_fold_maes, mlp_fold_rmses = [], []
        mlp_histories: list[FoldTrainResult] = []
        mlp_params_count: int | None = None
        mlp_elapsed = 0.0

        print(f"\n[Stage 2] Training PyTorch MLP (Magpie) on device={device}...", flush=True)
        for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
            set_global_seed(seed + fold_idx)
            X_tr_f, X_va_f = _build_fold_tabular_arrays(X_raw, tr_idx, va_idx)
            train_ds = TabularTensorDataset(X_tr_f, y_arr[tr_idx])
            val_ds = TabularTensorDataset(X_va_f, y_arr[va_idx])
            train_loader = TorchDataLoader(
                train_ds,
                batch_size=mlp_train_cfg.batch_size,
                shuffle=True,
                num_workers=mlp_train_cfg.num_workers,
            )
            val_loader = TorchDataLoader(
                val_ds,
                batch_size=mlp_train_cfg.batch_size,
                shuffle=False,
                num_workers=mlp_train_cfg.num_workers,
            )
            model_kwargs = {
                "in_dim": int(X_tr_f.shape[1]),
                "hidden_dim": int(m_cfg.get("hidden_dim", 256)),
                "n_blocks": int(m_cfg.get("n_blocks", 3)),
                "dropout": float(m_cfg.get("dropout", 0.15)),
            }
            mlp_model = TabularResidualMLP(**model_kwargs)
            if mlp_params_count is None:
                mlp_params_count = mlp_model.count_parameters()

            res = train_single_fold(
                model=mlp_model,
                train_loader=train_loader,
                val_loader=val_loader,
                y_train=y_arr[tr_idx],
                cfg=mlp_train_cfg,
                device=device,
                checkpoint_path=ckpt_root / f"mlp_fold_{fold_idx}_best.pt",
                tb_log_dir=tb_root / "mlp" / f"fold_{fold_idx}",
                fold=fold_idx,
                is_graph=False,
                model_kwargs=model_kwargs,
                prefix_label="MLP",
            )
            oof_mlp[va_idx] = res.val_preds
            mlp_fold_maes.append(res.best_val_mae)
            mlp_fold_rmses.append(res.best_val_rmse)
            mlp_histories.append(res)
            mlp_elapsed += res.elapsed_sec

        models_out["pytorch_mlp_magpie"] = ModelCVResult(
            name="pytorch_mlp_magpie",
            display_name="PyTorch MLP (Magpie)",
            representation="Composition (Magpie)",
            oof_mae=float(mean_absolute_error(y_arr, oof_mlp)),
            oof_rmse=float(root_mean_squared_error(y_arr, oof_mlp)),
            oof_r2=float(r2_score(y_arr, oof_mlp)),
            fold_maes=mlp_fold_maes,
            fold_rmses=mlp_fold_rmses,
            oof_pred=oof_mlp,
            elapsed_sec=mlp_elapsed,
            n_params=mlp_params_count,
            fold_histories=mlp_histories,
        )

    # 4. Hand-Written 3D Periodic Crystal GNN (CGCNN)
    g_cfg = dict(gnn_cfg or {})
    gnn_train_cfg = TrainingConfig(
        epochs=int(g_cfg.get("epochs", 120)),
        batch_size=int(g_cfg.get("batch_size", 64)),
        lr=float(g_cfg.get("lr", 1e-3)),
        weight_decay=float(g_cfg.get("weight_decay", 1e-5)),
        grad_clip_norm=float(g_cfg.get("grad_clip_norm", 2.0)),
        patience=int(g_cfg.get("patience", 20)),
        min_delta=float(g_cfg.get("min_delta", 1e-4)),
        lr_factor=float(g_cfg.get("lr_factor", 0.5)),
        lr_patience=int(g_cfg.get("lr_patience", 6)),
        min_lr=float(g_cfg.get("min_lr", 1e-5)),
        loss_fn=str(g_cfg.get("loss_fn", "huber")),
        num_workers=int(g_cfg.get("num_workers", 0)),
        log_every=int(g_cfg.get("log_every", 20)),
    )

    sample_graph = graph_dataset[0]
    node_in_dim = int(sample_graph.x.size(-1))
    edge_in_dim = int(sample_graph.edge_attr.size(-1))

    oof_gnn = np.zeros_like(y_arr, dtype=np.float64)
    gnn_fold_maes, gnn_fold_rmses = [], []
    gnn_histories: list[FoldTrainResult] = []
    gnn_params_count: int | None = None
    gnn_elapsed = 0.0

    print(f"\n[Stage 2] Training 3D Crystal GNN (CGCNN) on device={device}...", flush=True)
    for fold_idx, (tr_idx, va_idx) in enumerate(splits, start=1):
        set_global_seed(seed + fold_idx)
        train_graphs = graph_dataset[tr_idx.tolist()]
        val_graphs = graph_dataset[va_idx.tolist()]
        train_loader = PyGDataLoader(
            train_graphs,
            batch_size=gnn_train_cfg.batch_size,
            shuffle=True,
            num_workers=gnn_train_cfg.num_workers,
        )
        val_loader = PyGDataLoader(
            val_graphs,
            batch_size=gnn_train_cfg.batch_size,
            shuffle=False,
            num_workers=gnn_train_cfg.num_workers,
        )
        model_kwargs = {
            "node_in_dim": node_in_dim,
            "edge_in_dim": edge_in_dim,
            "hidden_dim": int(g_cfg.get("hidden_dim", 128)),
            "edge_dim": int(g_cfg.get("edge_dim", 64)),
            "n_conv": int(g_cfg.get("n_conv", 3)),
            "dropout": float(g_cfg.get("dropout", 0.1)),
            "use_z_embedding": bool(g_cfg.get("use_z_embedding", True)),
        }
        gnn_model = CrystalGraphConvNet(**model_kwargs)
        if gnn_params_count is None:
            gnn_params_count = gnn_model.count_parameters()

        res = train_single_fold(
            model=gnn_model,
            train_loader=train_loader,
            val_loader=val_loader,
            y_train=y_arr[tr_idx],
            cfg=gnn_train_cfg,
            device=device,
            checkpoint_path=ckpt_root / f"gnn_fold_{fold_idx}_best.pt",
            tb_log_dir=tb_root / "gnn" / f"fold_{fold_idx}",
            fold=fold_idx,
            is_graph=True,
            model_kwargs=model_kwargs,
            prefix_label="GNN",
        )
        oof_gnn[va_idx] = res.val_preds
        gnn_fold_maes.append(res.best_val_mae)
        gnn_fold_rmses.append(res.best_val_rmse)
        gnn_histories.append(res)
        gnn_elapsed += res.elapsed_sec

    models_out["crystal_gnn_3d"] = ModelCVResult(
        name="crystal_gnn_3d",
        display_name="Crystal GNN (3D CGCNN)",
        representation="3D Periodic Multigraph",
        oof_mae=float(mean_absolute_error(y_arr, oof_gnn)),
        oof_rmse=float(root_mean_squared_error(y_arr, oof_gnn)),
        oof_r2=float(r2_score(y_arr, oof_gnn)),
        fold_maes=gnn_fold_maes,
        fold_rmses=gnn_fold_rmses,
        oof_pred=oof_gnn,
        elapsed_sec=gnn_elapsed,
        n_params=gnn_params_count,
        fold_histories=gnn_histories,
    )

    return Stage2BenchmarkReport(
        models=models_out,
        y_true=y_arr,
        n_samples=len(df),
        n_chemsys=n_groups,
        n_splits=effective_splits,
        device=str(device),
    )

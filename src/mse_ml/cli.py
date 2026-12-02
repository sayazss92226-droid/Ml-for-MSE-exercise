"""CLI entrypoints shared by scripts/ and pyproject console_scripts."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import torch

from mse_ml.bo import run_bo_benchmark
from mse_ml.config import load_config, resolve_device, resolve_project_path, set_global_seed
from mse_ml.data import load_dataset_from_config
from mse_ml.features import featurize_compositions
from mse_ml.graphs import CrystalGraphDataset
from mse_ml.training import run_stage2_benchmark
from mse_ml.utils import (
    plot_bo_convergence,
    plot_leakage_comparison,
    plot_shap_summary,
    plot_stage2_comparison,
    plot_stage2_training_curves,
)
from mse_ml.validation import run_leakage_experiment


def _prepare_data_and_features(cfg: dict[str, Any], source_override: str | None = None):
    df = load_dataset_from_config(cfg, source_override=source_override)
    feat_cfg = cfg["features"]
    X_df, valid_mask = featurize_compositions(
        df,
        preset=feat_cfg.get("preset", "magpie"),
        n_jobs=int(feat_cfg.get("n_jobs", 1)),
        drop_zero_variance=bool(feat_cfg.get("drop_zero_variance", True)),
    )
    df = df.loc[valid_mask].reset_index(drop=True)
    print(f"[Features] Shape={X_df.shape}, unique chemsys={df['chemsys'].nunique()}", flush=True)
    return df, X_df


def run_leakage_from_args(
    args: argparse.Namespace,
    preloaded: tuple[Any, Any] | None = None,
) -> tuple[dict[str, Any], tuple[Any, Any]]:
    cfg = load_config(args.config)
    if args.max_samples is not None:
        cfg["data"]["max_samples"] = args.max_samples
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    out_dir = resolve_project_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X_df = preloaded if preloaded is not None else _prepare_data_and_features(cfg, source_override=args.source)
    leak_cfg = cfg["leakage_exp"]
    report = run_leakage_experiment(
        X_df=X_df,
        y=df["target"],
        groups=df[leak_cfg.get("group_col", "chemsys")],
        n_splits=int(leak_cfg.get("n_splits", 5)),
        xgb_params=leak_cfg.get("xgb_params"),
        seed=seed,
        compute_shap=bool(leak_cfg.get("compute_shap", True)),
        shap_max_samples=int(leak_cfg.get("shap_max_samples", 300)),
    )

    print("\n=== Anti-Data-Leakage Verification Summary ===", flush=True)
    print(report.summary_table().to_string(index=False), flush=True)
    print(f"Estimated Random-vs-GroupKFold optimism (MAE inflation): +{report.leakage_inflation_pct:.2f}%", flush=True)

    plot_leakage_comparison(report, out_dir / "leakage_comparison.png")
    if report.shap_values is not None:
        plot_shap_summary(report, out_dir / "shap_top_features.png")

    metrics = {
        "n_samples": int(len(df)),
        "n_chemsys": int(df["chemsys"].nunique()),
        "n_features": int(X_df.shape[1]),
        "leakage_inflation_pct": report.leakage_inflation_pct,
        "regimes": {k: v.to_summary_dict() for k, v in report.regimes.items()},
    }
    with (out_dir / "leakage_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics, (df, X_df)


def run_bo_from_args(
    args: argparse.Namespace,
    preloaded: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    cfg = load_config(args.config)
    if args.max_samples is not None:
        cfg["data"]["max_samples"] = args.max_samples
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if getattr(args, "n_iters", None) is not None:
        cfg["bo_exp"]["n_iters"] = args.n_iters
    if getattr(args, "n_trials", None) is not None:
        cfg["bo_exp"]["n_trials"] = args.n_trials

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    bo_cfg = cfg["bo_exp"]
    device = resolve_device(bo_cfg.get("device", "cpu"))
    out_dir = resolve_project_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df, X_df = preloaded if preloaded is not None else _prepare_data_and_features(cfg, source_override=args.source)
    print(
        f"[BO] Running {bo_cfg.get('n_trials', 5)} trials x {bo_cfg.get('n_iters', 40)} iters on device={device}...",
        flush=True,
    )
    report = run_bo_benchmark(
        X_df=X_df,
        y=df["target"],
        objective=bo_cfg.get("objective", "minimize"),
        n_init=int(bo_cfg.get("n_init", 15)),
        n_iters=int(bo_cfg.get("n_iters", 40)),
        n_trials=int(bo_cfg.get("n_trials", 5)),
        pca_dim=int(bo_cfg.get("pca_dim", 12)),
        acquisitions=list(bo_cfg.get("acquisitions", ["log_ei", "ucb"])),
        ucb_beta=float(bo_cfg.get("ucb_beta", 2.0)),
        top_k=int(bo_cfg.get("top_k", 10)),
        seed=seed,
        device=device,
    )

    summary = report.summary_dict()
    print("\n=== BoTorch Bayesian Optimization Summary ===", flush=True)
    print(f"Device: {device} | Objective: {report.objective} | Global Optimum: {report.global_optimum:.4f}", flush=True)
    for m, stats in summary["final_results"].items():
        print(
            f"  {m:8s} -> best={stats['final_best_mean']:.4f} +/- {stats['final_best_std']:.4f} | "
            f"Top-{report.top_k} recall={stats['final_topk_recall_mean']:.2%}",
            flush=True,
        )

    plot_bo_convergence(report, out_dir / "bo_convergence.png")
    with (out_dir / "bo_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Done] All artifacts saved to: {out_dir}", flush=True)
    return summary


def run_stage2_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    if args.max_samples is not None:
        cfg["data"]["max_samples"] = args.max_samples
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if getattr(args, "epochs", None) is not None:
        cfg["gnn"]["epochs"] = args.epochs
        cfg["mlp"]["epochs"] = min(int(cfg["mlp"].get("epochs", 80)), int(args.epochs))
    if getattr(args, "n_splits", None) is not None:
        cfg["cv"]["n_splits"] = args.n_splits
    if getattr(args, "skip_mlp", False):
        cfg["mlp"]["enabled"] = False

    seed = int(cfg.get("seed", 42))
    set_global_seed(seed)
    device = resolve_device(cfg.get("device", "auto"))
    out_dir = resolve_project_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    source_override = args.source
    if source_override == "synthetic":
        source_override = "synthetic_crystal"

    df = load_dataset_from_config(cfg, source_override=source_override)
    if "structure" not in df.columns or df["structure"].isna().any():
        raise ValueError("Stage 2 requires valid 3D pymatgen Structures in df['structure'].")

    eff_source = source_override or cfg["data"]["source"]
    dataset_tag = cfg["data"]["dataset_name"] if eff_source == "matminer" else eff_source
    graph_cfg = cfg["graph"]
    processed_root = resolve_project_path(graph_cfg.get("processed_dir", "data/processed"))
    processed_root.mkdir(parents=True, exist_ok=True)

    feat_cfg = cfg["features"]
    sample_tag = f"{dataset_tag}_n{len(df)}_s{seed}"
    magpie_cache = processed_root / f"{sample_tag}_magpie.pkl"
    if magpie_cache.exists():
        print(f"[Features] Loading cached Magpie features from {magpie_cache}", flush=True)
        with magpie_cache.open("rb") as f:
            X_df, valid_mask = pickle.load(f)
    else:
        X_df, valid_mask = featurize_compositions(
            df,
            preset=feat_cfg.get("preset", "magpie"),
            n_jobs=int(feat_cfg.get("n_jobs", 1)),
            drop_zero_variance=bool(feat_cfg.get("drop_zero_variance", True)),
        )
        with magpie_cache.open("wb") as f:
            pickle.dump((X_df, valid_mask), f)
        print(f"[Features] Cached Magpie features to {magpie_cache}", flush=True)

    df = df.loc[valid_mask].reset_index(drop=True)
    print(f"[Features] Aligned samples={len(df)}, Magpie shape={X_df.shape}, unique chemsys={df['chemsys'].nunique()}", flush=True)

    graph_dataset = CrystalGraphDataset(
        root=processed_root,
        structures=df["structure"].tolist(),
        targets=df["target"].tolist(),
        chemsys_list=df["chemsys"].tolist(),
        reduced_formulas=df["reduced_formula"].tolist(),
        cache_name=sample_tag,
        cutoff=float(graph_cfg.get("cutoff", 5.0)),
        max_neighbors=graph_cfg.get("max_neighbors", 12),
        num_rbf=int(graph_cfg.get("num_rbf", 40)),
        rbf_sigma=graph_cfg.get("rbf_sigma"),
        use_cutoff_envelope=bool(graph_cfg.get("use_cutoff_envelope", True)),
        shell_tol=float(graph_cfg.get("shell_tol", 1e-4)),
    )

    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[Stage 2] Device: {device} ({gpu_name}) | Dataset: {dataset_tag} ({len(graph_dataset)} graphs)", flush=True)

    cv_cfg = cfg["cv"]
    report = run_stage2_benchmark(
        df=df,
        X_df=X_df,
        graph_dataset=graph_dataset,
        output_dir=out_dir,
        device=device,
        n_splits=int(cv_cfg.get("n_splits", 5)),
        group_col=cv_cfg.get("group_col", "chemsys"),
        xgb_params=cfg.get("xgb_params"),
        mlp_cfg=cfg.get("mlp"),
        gnn_cfg=cfg.get("gnn"),
        run_mlp=bool(cfg.get("mlp", {}).get("enabled", True)),
        seed=seed,
    )

    print("\n=== Stage 2 GroupKFold(chemsys) Benchmark Summary ===", flush=True)
    print(report.summary_table().to_string(index=False), flush=True)

    plot_stage2_comparison(report, out_dir / "benchmark_comparison.png")
    plot_stage2_training_curves(report, out_dir / "training_curves.png")

    metrics = report.to_metrics_dict()
    metrics["dataset"] = dataset_tag
    metrics["target_col"] = cfg["data"].get("target_col")
    metrics["gpu_name"] = gpu_name
    with (out_dir / "benchmark_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[Done] Stage 2 artifacts saved to: {out_dir}", flush=True)
    print(f"[Tip] Launch TensorBoard: tensorboard --logdir {out_dir / 'tb_logs'}", flush=True)
    return metrics


def _build_parser(include_bo_flags: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_leakage_bo.yaml", help="Path to YAML config.")
    parser.add_argument("--source", choices=["matminer", "mp_api", "synthetic", "synthetic_crystal"], default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    if include_bo_flags:
        parser.add_argument("--n-iters", type=int, default=None)
        parser.add_argument("--n-trials", type=int, default=None)
    return parser


def _build_stage2_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2_crystal_gnn.yaml", help="Path to Stage 2 YAML config.")
    parser.add_argument("--source", choices=["matminer", "mp_api", "synthetic", "synthetic_crystal"], default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-splits", type=int, default=None)
    parser.add_argument("--skip-mlp", action="store_true")
    return parser


def leakage_entry() -> None:
    args = _build_parser(include_bo_flags=False).parse_args()
    run_leakage_from_args(args)


def bo_entry() -> None:
    args = _build_parser(include_bo_flags=True).parse_args()
    run_bo_from_args(args)


def stage1_entry() -> None:
    args = _build_parser(include_bo_flags=True).parse_args()
    _, preloaded = run_leakage_from_args(args)
    run_bo_from_args(args, preloaded=preloaded)


def stage2_entry() -> None:
    args = _build_stage2_parser().parse_args()
    run_stage2_from_args(args)

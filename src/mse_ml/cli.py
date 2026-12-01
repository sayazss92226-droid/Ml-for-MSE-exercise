"""CLI entrypoints shared by scripts/ and pyproject console_scripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from mse_ml.bo import run_bo_benchmark
from mse_ml.config import load_config, resolve_device, resolve_project_path, set_global_seed
from mse_ml.data import load_dataset_from_config
from mse_ml.features import featurize_compositions
from mse_ml.utils import plot_bo_convergence, plot_leakage_comparison, plot_shap_summary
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


def _build_parser(include_bo_flags: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage1_leakage_bo.yaml", help="Path to YAML config.")
    parser.add_argument("--source", choices=["matminer", "mp_api", "synthetic"], default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    if include_bo_flags:
        parser.add_argument("--n-iters", type=int, default=None)
        parser.add_argument("--n-trials", type=int, default=None)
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

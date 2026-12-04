"""CLI entrypoints shared by scripts/ and pyproject console_scripts."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from mse_ml.bo import run_bo_benchmark
from mse_ml.config import load_config, resolve_device, resolve_project_path, set_global_seed
from mse_ml.data import load_dataset_from_config
from mse_ml.features import featurize_compositions
from mse_ml.graphs import CrystalGraphDataset
from mse_ml.sim import (
    analyze_stage3_md,
    build_stage3_structures,
    run_stage3_dft,
    run_stage3_finetune,
    run_stage3_md,
    run_stage3_relaxation,
)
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


def run_stage3_build_from_args(args: argparse.Namespace):
    cfg = load_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))
    export_dir = args.output_dir if args.output_dir is not None else None
    structures, audits = build_stage3_structures(cfg, export_dir=export_dir)

    rows = [
        {
            "name": a.name,
            "formula": a.formula,
            "n_atoms": a.n_atoms,
            "spacegroup": f"{a.spacegroup_symbol} (#{a.spacegroup_number})",
            "min_dist_ang": f"{a.min_distance_ang:.3f}",
            "min_width_ang": f"{a.min_box_width_ang:.3f}",
            "vacuum_ang": f"{a.vacuum_gap_ang:.2f}" if a.vacuum_gap_ang is not None else "-",
            "fixed_atoms": a.n_fixed_atoms,
        }
        for a in audits
    ]
    summary_df = pd.DataFrame(rows)
    print("\n=== Stage 3.1 ASE Crystal Structures Summary ===", flush=True)
    print(summary_df.to_string(index=False), flush=True)
    if audits and audits[0].cif_path:
        print(f"[Done] Exported {len(audits)} CIFs to: {Path(audits[0].cif_path).parent}", flush=True)
    return structures, audits


def _print_md_analysis_summary(analysis_summary: dict[str, Any]) -> None:
    nve = analysis_summary.get("nve")
    if nve:
        print("\n=== Stage 3.2 NVE Energy Conservation Check ===", flush=True)
        print(
            f"System={nve['name']} ({nve['n_atoms']} atoms) | "
            f"Mean T={nve['mean_temperature_K']:.2f} K | "
            f"Drift={nve['drift_meV_per_atom_ps']:+.4f} meV/atom/ps | "
            f"Std(Etot)/Std(Ep)={nve['energy_fluct_ratio']:.4f} | "
            f"Time={nve['elapsed_s']:.1f}s",
            flush=True,
        )

    nvt_rows = analysis_summary.get("nvt_analysis", [])
    if nvt_rows:
        df_nvt = pd.DataFrame(
            [
                {
                    "name": r["name"],
                    "T_target_K": r["target_temperature_K"],
                    "rdf_peak_r_ang": r["rdf_first_peak_r_ang"],
                    "rdf_peak_g": r["rdf_first_peak_g"],
                    "species": r["msd_species"],
                    "max_msd_ang2": r["max_msd_ang2"],
                    "D_cm2_s": f"{r['D_cm2_s']:.3e}",
                    "fit_r2": r["msd_fit_r2"],
                }
                for r in nvt_rows
            ]
        )
        print("\n=== Stage 3.2 NVT RDF & Unwrapped MSD Summary ===", flush=True)
        print(df_nvt.to_string(index=False), flush=True)

    figs = analysis_summary.get("figures", {})
    if figs:
        print("[Figures]", flush=True)
        for k, v in figs.items():
            print(f"  - {k}: {v}", flush=True)


def run_stage3_relax_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))
    if getattr(args, "model", None) is not None:
        cfg.setdefault("mace", {})["model"] = args.model
    if getattr(args, "fmax", None) is not None:
        cfg.setdefault("relaxation", {})["fmax"] = float(args.fmax)
    if getattr(args, "optimizer", None) is not None:
        cfg.setdefault("relaxation", {})["optimizer"] = str(args.optimizer)

    summary = run_stage3_relaxation(cfg, output_dir=args.output_dir)
    rows = [summary["cu_bulk"], summary["cu_vacancy"]]
    if "li3ocl_schottky" in summary:
        rows.append(summary["li3ocl_schottky"])
    df_rel = pd.DataFrame(
        [
            {
                "name": r["name"],
                "n_atoms": r["n_atoms"],
                "converged": r["converged"],
                "steps": r["steps"],
                "init_fmax": r["initial_fmax_eV_ang"],
                "final_fmax": r["final_fmax_eV_ang"],
                "E_final_eV": r["final_energy_eV"],
                "time_s": r["elapsed_s"],
            }
            for r in rows
        ]
    )
    print("\n=== Stage 3.2 MACE-MP Relaxation Summary ===", flush=True)
    print(df_rel.to_string(index=False), flush=True)
    vac = summary["cu_vacancy_metrics"]
    print(
        f"[Cu Vacancy] a_init={vac['a_init_ang']:.4f} A -> a_eq={vac['a_eq_ang']:.4f} A | "
        f"E_vac(unrelaxed)={vac['e_vac_unrelaxed_eV']:.4f} eV | "
        f"E_vac(relaxed)={vac['e_vac_relaxed_eV']:.4f} eV | "
        f"relax_gain={vac['relaxation_gain_eV']:+.4f} eV",
        flush=True,
    )
    return summary


def run_stage3_md_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))
    if getattr(args, "analyze_only", False):
        analysis_summary = analyze_stage3_md(cfg, md_dir=args.output_dir)
        _print_md_analysis_summary(analysis_summary)
        return {"analysis": analysis_summary}

    result = run_stage3_md(cfg, output_dir=args.output_dir)
    _print_md_analysis_summary(result["analysis"])
    return result


def run_stage3_finetune_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    set_global_seed(int(cfg.get("seed", 42)))
    if getattr(args, "epochs", None) is not None:
        cfg.setdefault("finetune", {}).setdefault("training", {})["max_num_epochs"] = int(args.epochs)

    summary = run_stage3_finetune(cfg, output_dir=args.output_dir)
    before = summary["before_valid_eval"]
    after = summary["after_valid_eval"]
    comp_df = pd.DataFrame(
        [
            {
                "stage": f"Zero-shot ({summary['foundation_model']})",
                "force_rmse_meV_A": before["force_rmse_meV_ang"],
                "force_mae_meV_A": before["force_mae_meV_ang"],
                "force_r2": before["force_r2"],
                "shifted_E_rmse_meV_atom": before["energy_shifted_rmse_meV_atom"],
            },
            {
                "stage": "Fine-tuned (.model)",
                "force_rmse_meV_A": after["force_rmse_meV_ang"],
                "force_mae_meV_A": after["force_mae_meV_ang"],
                "force_r2": after["force_r2"],
                "shifted_E_rmse_meV_atom": after["energy_shifted_rmse_meV_atom"],
            },
        ]
    )
    print("\n=== Stage 3.3 Toy uMLIP Fine-Tuning Validation Summary ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print(
        f"[Result] Force RMSE reduction: {summary['force_rmse_reduction_pct']:.2f}% | "
        f"Train time: {summary['train_elapsed_s']:.1f}s | Model: {summary['finetuned_model_path']}",
        flush=True,
    )
    smoke = summary.get("ase_smoke_test")
    if smoke:
        rel = smoke["relax"]
        nve = smoke["nve"]
        print(
            f"[ASE Drop-In] Relax converged={rel['converged']} ({rel['steps']} steps, fmax={rel['final_fmax_eV_ang']:.4f}) | "
            f"NVE drift={nve['drift_meV_per_atom_ps']:+.4f} meV/atom/ps",
            flush=True,
        )
    print(f"[Figure] {summary['figure_path']}", flush=True)
    return summary


def run_stage3_dft_from_args(args: argparse.Namespace) -> dict[str, Any]:
    cfg = load_config(args.config)
    summary = run_stage3_dft(cfg, output_dir=args.output_dir)

    df_ecut = pd.DataFrame(
        [
            {
                "ecutwfc_ry": int(r["ecutwfc_ry"]),
                "kpts": r["kpts"],
                "E_per_atom_eV": r["energy_per_atom_eV"],
                "dE_meV_atom": r["delta_e_meV_atom"],
                "scf_iters": r["n_scf_iters"],
                "converged": r["converged"],
                "time_s": r["elapsed_s"],
            }
            for r in summary["ecutwfc_sweep"]
        ]
    )
    df_kpts = pd.DataFrame(
        [
            {
                "kpts": r["kpts"],
                "ibz_kpts": r["n_ibz_kpts"],
                "ecutwfc_ry": int(r["ecutwfc_ry"]),
                "E_per_atom_eV": r["energy_per_atom_eV"],
                "dE_meV_atom": r["delta_e_meV_atom"],
                "scf_iters": r["n_scf_iters"],
                "converged": r["converged"],
                "time_s": r["elapsed_s"],
            }
            for r in summary["kpts_sweep"]
        ]
    )
    print("\n=== Stage 3.4 QE DFT: Si Cutoff Energy Convergence ===", flush=True)
    print(df_ecut.to_string(index=False), flush=True)
    print("\n=== Stage 3.4 QE DFT: Si k-Point Mesh Convergence ===", flush=True)
    print(df_kpts.to_string(index=False), flush=True)
    print(
        f"[Recommended <= {summary['convergence_threshold_meV_atom']} meV/atom] "
        f"ecutwfc={summary['recommended_ecutwfc_ry']} Ry | kpts={summary['recommended_kpts']}",
        flush=True,
    )
    print(f"[Figure] {summary['figure_path']}", flush=True)
    return summary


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


def _build_stage3_build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3_simulation.yaml", help="Path to Stage 3 YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override CIF export directory.")
    return parser


def _build_stage3_relax_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3_simulation.yaml", help="Path to Stage 3 YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override relaxation output directory.")
    parser.add_argument("--model", default=None, help="Override MACE model key or local .model path.")
    parser.add_argument("--fmax", type=float, default=None, help="Override force convergence threshold (eV/A).")
    parser.add_argument("--optimizer", choices=["BFGS", "FIRE"], default=None, help="Override optimizer.")
    return parser


def _build_stage3_md_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3_simulation.yaml", help="Path to Stage 3 YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override MD output directory.")
    parser.add_argument("--analyze-only", action="store_true", help="Skip MD and analyze existing trajectories.")
    return parser


def _build_stage3_finetune_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3_finetune.yaml", help="Path to Stage 3.3 YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override fine-tuning output directory.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max_num_epochs.")
    return parser


def _build_stage3_dft_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage3_dft.yaml", help="Path to Stage 3.4 DFT YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override DFT output directory.")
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


def stage3_build_entry() -> None:
    args = _build_stage3_build_parser().parse_args()
    run_stage3_build_from_args(args)


def stage3_relax_entry() -> None:
    args = _build_stage3_relax_parser().parse_args()
    run_stage3_relax_from_args(args)


def stage3_md_entry() -> None:
    args = _build_stage3_md_parser().parse_args()
    run_stage3_md_from_args(args)


def stage3_finetune_entry() -> None:
    args = _build_stage3_finetune_parser().parse_args()
    run_stage3_finetune_from_args(args)


def stage3_dft_entry() -> None:
    args = _build_stage3_dft_parser().parse_args()
    run_stage3_dft_from_args(args)

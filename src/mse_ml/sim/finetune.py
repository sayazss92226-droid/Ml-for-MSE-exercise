"""Stage 3.3: Toy uMLIP fine-tuning pipeline (.extxyz contract, mace_run_train, ASE drop-in)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import read as ase_read
from ase.io import write as ase_write

from mse_ml.config import resolve_device, resolve_project_path
from mse_ml.sim.md import run_nve_md
from mse_ml.sim.relax import build_mace_calculator, relax_structure
from mse_ml.sim.structures import build_bulk_supercell


def generate_toy_reference_dataset(
    output_dir: str | Path,
    element: str = "Cu",
    a: float = 3.615,
    supercell: tuple[int, int, int] = (2, 2, 2),
    n_train: int = 36,
    n_valid: int = 12,
    rattle_stdev_range: tuple[float, float] = (0.03, 0.12),
    strain_range: tuple[float, float] = (-0.025, 0.025),
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
    seed: int = 42,
) -> dict[str, Any]:
    """Generate strained + rattled Cu frames labeled with conservative EMT energy & forces."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(int(seed))
    base = build_bulk_supercell(
        element=element,
        crystalstructure="fcc",
        a=float(a),
        cubic=True,
        supercell=tuple(int(x) for x in supercell),
    )
    emt = EMT()

    def _make_split(n_frames: int) -> list[Atoms]:
        frames: list[Atoms] = []
        for _ in range(n_frames):
            strain = float(rng.uniform(float(strain_range[0]), float(strain_range[1])))
            stdev = float(rng.uniform(float(rattle_stdev_range[0]), float(rattle_stdev_range[1])))
            atoms = base.copy()
            atoms.set_cell(base.cell.array * (1.0 + strain), scale_atoms=True)
            disp = rng.normal(0.0, stdev, size=(len(atoms), 3))
            disp -= disp.mean(axis=0, keepdims=True)
            atoms.positions = atoms.positions + disp

            atoms.calc = emt
            energy = float(atoms.get_potential_energy())
            forces = np.asarray(atoms.get_forces(), dtype=float)
            atoms.calc = None

            atoms.info[energy_key] = energy
            atoms.info["config_type"] = "cu_thermal_strain"
            atoms.info["strain"] = round(strain, 6)
            atoms.info["rattle_stdev"] = round(stdev, 6)
            atoms.arrays[forces_key] = forces
            frames.append(atoms)
        return frames

    train_frames = _make_split(int(n_train))
    valid_frames = _make_split(int(n_valid))

    train_path = out_dir / "train.extxyz"
    valid_path = out_dir / "valid.extxyz"
    ase_write(str(train_path), train_frames, format="extxyz")
    ase_write(str(valid_path), valid_frames, format="extxyz")

    return {
        "train_path": str(train_path),
        "valid_path": str(valid_path),
        "n_train": int(n_train),
        "n_valid": int(n_valid),
        "energy_key": energy_key,
        "forces_key": forces_key,
    }


def validate_extxyz_contract(
    path: str | Path,
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
    min_distance_threshold: float = 1.5,
) -> dict[str, Any]:
    """Validate .extxyz dataset schema (PBC, energy/forces keys, shapes, no atomic overlap)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"extxyz file not found: {file_path}")

    loaded = ase_read(str(file_path), index=":")
    frames = loaded if isinstance(loaded, list) else [loaded]
    if not frames:
        raise ValueError(f"No frames found in {file_path}.")

    energies: list[float] = []
    all_forces: list[np.ndarray] = []
    atom_counts: list[int] = []

    for idx, frame in enumerate(frames):
        if not all(bool(x) for x in frame.pbc):
            raise ValueError(f"Frame {idx} in {file_path} must have 3D PBC enabled.")
        if energy_key not in frame.info:
            raise ValueError(f"Frame {idx} missing info key {energy_key!r}.")
        e_val = float(frame.info[energy_key])
        if not np.isfinite(e_val):
            raise ValueError(f"Frame {idx} has non-finite {energy_key!r}: {e_val}.")

        if forces_key not in frame.arrays:
            raise ValueError(f"Frame {idx} missing arrays key {forces_key!r}.")
        f_arr = np.asarray(frame.arrays[forces_key], dtype=float)
        if f_arr.shape != (len(frame), 3):
            raise ValueError(
                f"Frame {idx} {forces_key!r} shape {f_arr.shape} != expected {(len(frame), 3)}."
            )
        if not np.all(np.isfinite(f_arr)):
            raise ValueError(f"Frame {idx} has non-finite values in {forces_key!r}.")

        dmat = frame.get_all_distances(mic=True)
        np.fill_diagonal(dmat, np.inf)
        min_d = float(np.min(dmat))
        if min_d < float(min_distance_threshold):
            raise ValueError(
                f"Atomic overlap in frame {idx} of {file_path}: min_dist={min_d:.4f} A "
                f"< threshold={min_distance_threshold:.4f} A."
            )

        energies.append(e_val)
        all_forces.append(f_arr.reshape(-1))
        atom_counts.append(len(frame))

    f_flat = np.concatenate(all_forces, axis=0)
    return {
        "path": str(file_path),
        "n_frames": len(frames),
        "n_atoms_min": int(min(atom_counts)),
        "n_atoms_max": int(max(atom_counts)),
        "energy_range_eV": [round(float(min(energies)), 6), round(float(max(energies)), 6)],
        "force_rms_eV_ang": round(float(np.sqrt(np.mean(f_flat**2))), 6),
    }


def _resolve_mace_run_train(mace_bin: str | Path | None = None) -> str:
    if mace_bin is not None:
        return str(mace_bin)
    sibling = Path(sys.executable).parent / "mace_run_train"
    if sibling.exists():
        return str(sibling)
    found = shutil.which("mace_run_train")
    if found:
        return found
    raise FileNotFoundError("Could not locate 'mace_run_train' executable.")


def build_mace_finetune_command(
    train_path: str | Path,
    valid_path: str | Path,
    work_dir: str | Path,
    cfg: dict[str, Any],
    mace_bin: str | Path | None = None,
) -> list[str]:
    """Build the mace_run_train CLI command for single-head foundation fine-tuning."""
    ft_cfg = cfg["finetune"]
    train_cfg = ft_cfg["training"]
    wdir = Path(work_dir)
    exe = _resolve_mace_run_train(mace_bin)
    device_str = str(resolve_device(str(cfg.get("device", "auto"))))

    cmd = [
        exe,
        "--name", str(ft_cfg.get("experiment_name", "cu_emt_ft")),
        "--foundation_model", str(ft_cfg.get("foundation_model", "small")),
        "--multiheads_finetuning=False",
        "--train_file", str(train_path),
        "--valid_file", str(valid_path),
        "--energy_key", str(ft_cfg.get("energy_key", "REF_energy")),
        "--forces_key", str(ft_cfg.get("forces_key", "REF_forces")),
        "--E0s", str(train_cfg.get("e0s", "average")),
        "--device", device_str,
        "--default_dtype", str(cfg.get("dtype", "float32")),
        "--max_num_epochs", str(int(train_cfg.get("max_num_epochs", 40))),
        "--batch_size", str(int(train_cfg.get("batch_size", 4))),
        "--valid_batch_size", str(int(train_cfg.get("valid_batch_size", 4))),
        "--lr", str(float(train_cfg.get("lr", 0.002))),
        "--energy_weight", str(float(train_cfg.get("energy_weight", 10.0))),
        "--forces_weight", str(float(train_cfg.get("forces_weight", 100.0))),
        "--eval_interval", str(int(train_cfg.get("eval_interval", 1))),
        "--seed", str(int(cfg.get("seed", 42))),
        "--work_dir", str(wdir),
        "--model_dir", str(wdir / "models"),
        "--checkpoints_dir", str(wdir / "checkpoints"),
        "--results_dir", str(wdir / "results"),
        "--log_dir", str(wdir / "logs"),
    ]
    if bool(train_cfg.get("ema", True)):
        cmd.extend(["--ema", "--ema_decay", str(float(train_cfg.get("ema_decay", 0.99)))])
    return cmd


def parse_mace_training_metrics(
    results_dir: str | Path,
    experiment_name: str,
) -> list[dict[str, Any]]:
    """Parse MACE JSONL *_train.txt evaluation metrics across epochs."""
    rdir = Path(results_dir)
    candidates = sorted(rdir.glob(f"{experiment_name}*_train.txt"))
    if not candidates:
        candidates = sorted(rdir.glob("*_train.txt"))
    if not candidates:
        return []

    by_epoch: dict[int, dict[str, Any]] = {}
    with candidates[0].open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("mode") != "eval" or rec.get("epoch") is None:
                continue
            epoch = int(rec["epoch"])
            by_epoch[epoch] = {
                "epoch": epoch,
                "loss": float(rec.get("loss", 0.0)),
                "rmse_e_per_atom_meV": float(rec.get("rmse_e_per_atom", 0.0)) * 1000.0,
                "rmse_f_meV_ang": float(rec.get("rmse_f", 0.0)) * 1000.0,
            }

    return [by_epoch[k] for k in sorted(by_epoch)]


def evaluate_calculator_on_extxyz(
    frames: list[Atoms],
    calculator,
    energy_key: str = "REF_energy",
    forces_key: str = "REF_forces",
) -> dict[str, Any]:
    """Evaluate any ASE calculator against REF_energy and REF_forces in extxyz frames."""
    if not frames:
        raise ValueError("Cannot evaluate on empty frame list.")

    e_ref_pa: list[float] = []
    e_pred_pa: list[float] = []
    f_ref_list: list[np.ndarray] = []
    f_pred_list: list[np.ndarray] = []

    for frame in frames:
        n_atoms = len(frame)
        e_ref = float(frame.info[energy_key])
        f_ref = np.asarray(frame.arrays[forces_key], dtype=float)

        work = Atoms(
            symbols=frame.get_chemical_symbols(),
            positions=frame.get_positions(),
            cell=frame.get_cell(),
            pbc=frame.get_pbc(),
        )
        work.calc = calculator
        e_pred = float(work.get_potential_energy())
        f_pred = np.asarray(work.get_forces(), dtype=float)

        e_ref_pa.append(e_ref / n_atoms)
        e_pred_pa.append(e_pred / n_atoms)
        f_ref_list.append(f_ref.reshape(-1))
        f_pred_list.append(f_pred.reshape(-1))

    e_ref_arr = np.asarray(e_ref_pa, dtype=float)
    e_pred_arr = np.asarray(e_pred_pa, dtype=float)
    f_ref_arr = np.concatenate(f_ref_list, axis=0)
    f_pred_arr = np.concatenate(f_pred_list, axis=0)

    f_err = f_pred_arr - f_ref_arr
    force_rmse_meV_ang = float(np.sqrt(np.mean(f_err**2)) * 1000.0)
    force_mae_meV_ang = float(np.mean(np.abs(f_err)) * 1000.0)
    ss_res = float(np.sum(f_err**2))
    ss_tot = float(np.sum((f_ref_arr - np.mean(f_ref_arr)) ** 2))
    force_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

    e_diff = e_pred_arr - e_ref_arr
    mean_offset = float(np.mean(e_diff))
    energy_raw_rmse_meV_atom = float(np.sqrt(np.mean(e_diff**2)) * 1000.0)
    energy_shifted_rmse_meV_atom = float(np.sqrt(np.mean((e_diff - mean_offset) ** 2)) * 1000.0)

    return {
        "force_rmse_meV_ang": round(force_rmse_meV_ang, 4),
        "force_mae_meV_ang": round(force_mae_meV_ang, 4),
        "force_r2": round(float(force_r2), 6),
        "energy_raw_rmse_meV_atom": round(energy_raw_rmse_meV_atom, 4),
        "energy_shifted_rmse_meV_atom": round(energy_shifted_rmse_meV_atom, 4),
        "mean_energy_offset_eV_atom": round(mean_offset, 6),
        "f_ref": f_ref_arr,
        "f_pred": f_pred_arr,
        "e_ref_pa": e_ref_arr,
        "e_pred_pa": e_pred_arr,
    }


def plot_finetune_validation(
    history: list[dict[str, Any]],
    before_eval: dict[str, Any],
    after_eval: dict[str, Any],
    fig_path: str | Path,
) -> Path:
    """Plot validation Force RMSE training curve and before/after force parity scatter."""
    out_path = Path(fig_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)

    if history:
        epochs = [h["epoch"] for h in history]
        f_rmses = [h["rmse_f_meV_ang"] for h in history]
        axes[0].plot(
            epochs,
            f_rmses,
            color="#d62728",
            marker="o",
            markersize=3.5,
            linewidth=1.8,
            label="Fine-tuned Valid Force RMSE",
        )
    axes[0].axhline(
        float(before_eval["force_rmse_meV_ang"]),
        color="#1f77b4",
        linestyle="--",
        linewidth=1.5,
        label=f"Zero-shot MACE-MP ({before_eval['force_rmse_meV_ang']:.2f} meV/Å)",
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Force RMSE (meV/Å)")
    axes[0].set_title("uMLIP Fine-Tuning Convergence")
    axes[0].legend(loc="best", frameon=True)
    axes[0].grid(alpha=0.25)

    f_ref_b = np.asarray(before_eval["f_ref"], dtype=float)
    f_pred_b = np.asarray(before_eval["f_pred"], dtype=float)
    f_ref_a = np.asarray(after_eval["f_ref"], dtype=float)
    f_pred_a = np.asarray(after_eval["f_pred"], dtype=float)

    lim_lo = float(min(f_ref_b.min(), f_pred_b.min(), f_ref_a.min(), f_pred_a.min())) * 1.05
    lim_hi = float(max(f_ref_b.max(), f_pred_b.max(), f_ref_a.max(), f_pred_a.max())) * 1.05

    axes[1].scatter(
        f_ref_b,
        f_pred_b,
        s=14,
        alpha=0.35,
        color="#7f7f7f",
        label=f"Zero-shot (RMSE={before_eval['force_rmse_meV_ang']:.1f} meV/Å)",
    )
    axes[1].scatter(
        f_ref_a,
        f_pred_a,
        s=16,
        alpha=0.65,
        color="#e6550d",
        label=f"Fine-tuned (RMSE={after_eval['force_rmse_meV_ang']:.1f} meV/Å)",
    )
    axes[1].plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=1.2, label="$y=x$")
    axes[1].set_xlim(lim_lo, lim_hi)
    axes[1].set_ylim(lim_lo, lim_hi)
    axes[1].set_xlabel(r"Reference Force Component $F_{\mathrm{ref}}$ (eV/Å)")
    axes[1].set_ylabel(r"Predicted Force Component $F_{\mathrm{pred}}$ (eV/Å)")
    axes[1].set_title("Held-Out Validation Force Parity")
    axes[1].legend(loc="best", frameon=True)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def _locate_finetuned_model(model_dir: Path, experiment_name: str) -> Path:
    swa_candidates = sorted(model_dir.glob(f"{experiment_name}*_swa.model"))
    if swa_candidates:
        return swa_candidates[-1]
    exact = model_dir / f"{experiment_name}.model"
    if exact.exists():
        return exact
    any_models = sorted(model_dir.glob("*.model"), key=lambda p: p.stat().st_mtime)
    if any_models:
        return any_models[-1]
    raise FileNotFoundError(f"No fine-tuned .model file found in {model_dir}.")


def _strip_eval_arrays(eval_dict: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in eval_dict.items() if not isinstance(v, np.ndarray)}


def run_stage3_finetune(
    cfg: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3.3 end-to-end: .extxyz dataset -> zero-shot eval -> mace_run_train -> ASE verify."""
    ft_cfg = cfg["finetune"]
    ds_cfg = ft_cfg["dataset"]
    out_dir = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else resolve_project_path(ft_cfg.get("output_dir", "outputs/stage3/finetune"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    energy_key = str(ft_cfg.get("energy_key", "REF_energy"))
    forces_key = str(ft_cfg.get("forces_key", "REF_forces"))
    seed = int(cfg.get("seed", 42))
    device_cfg = str(cfg.get("device", "auto"))
    dtype_cfg = str(cfg.get("dtype", "float32"))

    ds_info = generate_toy_reference_dataset(
        output_dir=out_dir / "data",
        element=str(ds_cfg.get("element", "Cu")),
        a=float(ds_cfg.get("a", 3.615)),
        supercell=tuple(int(x) for x in ds_cfg.get("supercell", [2, 2, 2])),
        n_train=int(ds_cfg.get("n_train", 36)),
        n_valid=int(ds_cfg.get("n_valid", 12)),
        rattle_stdev_range=tuple(float(x) for x in ds_cfg.get("rattle_stdev_range", [0.03, 0.12])),
        strain_range=tuple(float(x) for x in ds_cfg.get("strain_range", [-0.025, 0.025])),
        energy_key=energy_key,
        forces_key=forces_key,
        seed=seed,
    )
    train_audit = validate_extxyz_contract(ds_info["train_path"], energy_key=energy_key, forces_key=forces_key)
    valid_audit = validate_extxyz_contract(ds_info["valid_path"], energy_key=energy_key, forces_key=forces_key)

    valid_frames = ase_read(ds_info["valid_path"], index=":")
    if not isinstance(valid_frames, list):
        valid_frames = [valid_frames]

    foundation_calc = build_mace_calculator(
        model=str(ft_cfg.get("foundation_model", "small")),
        device=device_cfg,
        dtype=dtype_cfg,
    )
    before_eval = evaluate_calculator_on_extxyz(
        valid_frames, foundation_calc, energy_key=energy_key, forces_key=forces_key
    )

    cmd = build_mace_finetune_command(
        train_path=ds_info["train_path"],
        valid_path=ds_info["valid_path"],
        work_dir=out_dir,
        cfg=cfg,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    train_elapsed = time.perf_counter() - t0
    log_file = out_dir / "mace_run_train.log"
    log_file.write_text(
        "COMMAND:\n" + " ".join(cmd) + "\n\nSTDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr,
        encoding="utf-8",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"mace_run_train failed (rc={proc.returncode}). Inspect log: {log_file}"
        )

    exp_name = str(ft_cfg.get("experiment_name", "cu_emt_ft"))
    model_path = _locate_finetuned_model(out_dir / "models", exp_name)
    finetuned_calc = build_mace_calculator(
        model=str(model_path),
        device=device_cfg,
        dtype=dtype_cfg,
    )
    after_eval = evaluate_calculator_on_extxyz(
        valid_frames, finetuned_calc, energy_key=energy_key, forces_key=forces_key
    )

    history = parse_mace_training_metrics(out_dir / "results", exp_name)
    fig_path = plot_finetune_validation(
        history=history,
        before_eval=before_eval,
        after_eval=after_eval,
        fig_path=out_dir / "figures" / "finetune_validation.png",
    )

    smoke_cfg = ft_cfg.get("ase_smoke_test", {})
    smoke_summary: dict[str, Any] | None = None
    if bool(smoke_cfg.get("enabled", True)):
        test_atoms = build_bulk_supercell(
            element=str(ds_cfg.get("element", "Cu")),
            crystalstructure="fcc",
            a=float(ds_cfg.get("a", 3.615)),
            cubic=True,
            supercell=tuple(int(x) for x in ds_cfg.get("supercell", [2, 2, 2])),
        )
        test_atoms.rattle(stdev=0.06, seed=seed + 99)
        relaxed_atoms, relax_res = relax_structure(
            test_atoms,
            calculator=finetuned_calc,
            name="cu_finetuned_smoke",
            optimizer="BFGS",
            fmax=float(smoke_cfg.get("relax_fmax", 0.02)),
            max_steps=int(smoke_cfg.get("relax_max_steps", 60)),
            relax_cell=False,
        )
        nve_res = run_nve_md(
            atoms=relaxed_atoms,
            calculator=finetuned_calc,
            output_dir=out_dir / "ase_smoke_md",
            name="cu_finetuned_nve",
            init_temperature_K=float(smoke_cfg.get("nve_init_temp_K", 400.0)),
            timestep_fs=1.0,
            steps=int(smoke_cfg.get("nve_steps", 200)),
            log_interval=int(smoke_cfg.get("nve_log_interval", 10)),
            seed=seed,
        )
        smoke_summary = {
            "relax": relax_res.to_dict(),
            "nve": nve_res,
        }

    f_before = float(before_eval["force_rmse_meV_ang"])
    f_after = float(after_eval["force_rmse_meV_ang"])
    force_reduction_pct = ((f_before - f_after) / f_before * 100.0) if f_before > 0 else 0.0

    summary = {
        "experiment_name": exp_name,
        "foundation_model": str(ft_cfg.get("foundation_model", "small")),
        "finetuned_model_path": str(model_path),
        "train_elapsed_s": round(train_elapsed, 3),
        "n_epochs_logged": len(history),
        "dataset": {
            "train": train_audit,
            "valid": valid_audit,
        },
        "before_valid_eval": _strip_eval_arrays(before_eval),
        "after_valid_eval": _strip_eval_arrays(after_eval),
        "force_rmse_reduction_pct": round(force_reduction_pct, 2),
        "figure_path": str(fig_path),
        "mace_log_path": str(log_file),
        "ase_smoke_test": smoke_summary,
    }
    with (out_dir / "finetune_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

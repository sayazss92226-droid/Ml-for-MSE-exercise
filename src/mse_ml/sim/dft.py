"""Stage 3.4: Minimal Quantum ESPRESSO (pw.x) DFT SCF convergence suite via ASE."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from ase import Atoms
from ase.build import bulk
from ase.calculators.espresso import Espresso, EspressoProfile

from mse_ml.config import resolve_project_path


def resolve_pw_command(configured_cmd: str | None = None) -> str:
    """Resolve the Quantum ESPRESSO pw.x executable path."""
    candidates: list[str] = []
    if configured_cmd:
        candidates.append(str(configured_cmd))
    candidates.append("/home/rog/anaconda3/envs/qe-dft/bin/pw.x")
    which_pw = shutil.which("pw.x")
    if which_pw:
        candidates.append(which_pw)

    for cand in candidates:
        p = Path(cand)
        if p.exists() and os.access(p, os.X_OK):
            return str(p)

    raise FileNotFoundError(
        "Quantum ESPRESSO 'pw.x' not found. Install it in isolated env via: "
        "conda create -y -n qe-dft -c conda-forge qe"
    )


def ensure_pseudopotential(
    pseudo_dir: str | Path,
    filename: str,
    url: str,
) -> Path:
    """Ensure a UPF pseudopotential file exists locally, downloading it if missing."""
    pdir = Path(pseudo_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    target = pdir / filename
    if target.exists() and target.stat().st_size > 1024:
        return target

    urllib.request.urlretrieve(url, str(target))
    text_head = target.read_text(encoding="utf-8", errors="ignore")[:512]
    if "<UPF" not in text_head and "UPF" not in text_head:
        raise ValueError(f"Downloaded file {target} does not look like a valid UPF pseudopotential.")
    return target


def parse_qe_pwo_metadata(pwo_path: str | Path) -> dict[str, Any]:
    """Parse SCF convergence, iteration count, IBZ k-points, and total Ry energy from espresso.pwo."""
    path = Path(pwo_path)
    if not path.exists():
        raise FileNotFoundError(f"QE output file not found: {path}")
    text = path.read_text(encoding="utf-8", errors="ignore")

    converged = "convergence has been achieved" in text
    iter_match = re.search(r"convergence has been achieved in\s+(\d+)\s+iterations", text)
    kpt_match = re.search(r"number of k points=\s*(\d+)", text)
    energy_matches = re.findall(r"!\s+total energy\s+=\s+([+-]?\d+\.\d+)\s+Ry", text)

    return {
        "converged": bool(converged),
        "n_scf_iters": int(iter_match.group(1)) if iter_match else None,
        "n_ibz_kpts": int(kpt_match.group(1)) if kpt_match else None,
        "total_energy_ry": float(energy_matches[-1]) if energy_matches else None,
    }


def run_single_qe_scf(
    atoms: Atoms,
    pw_command: str,
    pseudo_dir: str | Path,
    pseudo_file: str,
    run_dir: str | Path,
    ecutwfc_ry: float,
    ecutrho_factor: float = 8.0,
    kpts: tuple[int, int, int] = (6, 6, 6),
    conv_thr: float = 1.0e-8,
    occupations: str = "fixed",
    omp_num_threads: int = 4,
) -> dict[str, Any]:
    """Run a single static QE pw.x SCF calculation through ASE Espresso calculator."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    work = atoms.copy()

    unique_elems = sorted(set(work.get_chemical_symbols()))
    pseudopotentials = {elem: str(pseudo_file) for elem in unique_elems}

    ecut_val = float(ecutwfc_ry)
    ecutrho_val = float(ecut_val * float(ecutrho_factor))
    k_tuple = tuple(int(k) for k in kpts)

    profile = EspressoProfile(command=str(pw_command), pseudo_dir=str(pseudo_dir))
    calc = Espresso(
        profile=profile,
        directory=str(rdir),
        pseudopotentials=pseudopotentials,
        input_data={
            "control": {
                "calculation": "scf",
                "disk_io": "none",
            },
            "system": {
                "ecutwfc": ecut_val,
                "ecutrho": ecutrho_val,
                "occupations": str(occupations),
            },
            "electrons": {
                "conv_thr": float(conv_thr),
            },
        },
        kpts=k_tuple,
    )
    work.calc = calc

    prev_omp = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = str(int(omp_num_threads))
    t0 = time.perf_counter()
    try:
        energy_eV = float(work.get_potential_energy())
    finally:
        if prev_omp is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = prev_omp
    elapsed = time.perf_counter() - t0

    pwo_path = rdir / "espresso.pwo"
    meta = parse_qe_pwo_metadata(pwo_path)
    n_atoms = len(work)

    return {
        "ecutwfc_ry": ecut_val,
        "ecutrho_ry": ecutrho_val,
        "kpts": f"{k_tuple[0]}x{k_tuple[1]}x{k_tuple[2]}",
        "k_grid": int(k_tuple[0]),
        "n_atoms": int(n_atoms),
        "energy_eV": round(energy_eV, 8),
        "energy_per_atom_eV": round(energy_eV / n_atoms, 8),
        "n_scf_iters": meta["n_scf_iters"],
        "n_ibz_kpts": meta["n_ibz_kpts"],
        "elapsed_s": round(elapsed, 3),
        "converged": bool(meta["converged"]),
        "pwo_path": str(pwo_path),
    }


def compute_convergence_deltas(
    records: list[dict[str, Any]],
    threshold_meV: float = 1.0,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Compute per-atom energy differences (meV/atom) vs the finest grid/cutoff reference."""
    if not records:
        return [], None

    e_ref = float(records[-1]["energy_per_atom_eV"])
    enriched: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        delta_meV = (float(item["energy_per_atom_eV"]) - e_ref) * 1000.0
        item["delta_e_meV_atom"] = round(delta_meV, 4)
        item["abs_delta_e_meV_atom"] = round(abs(delta_meV), 4)
        enriched.append(item)

    recommended: dict[str, Any] | None = None
    thresh = float(threshold_meV)
    for idx in range(len(enriched)):
        if all(r["abs_delta_e_meV_atom"] <= thresh for r in enriched[idx:]):
            recommended = enriched[idx]
            break

    return enriched, recommended


def plot_dft_convergence(
    ecut_records: list[dict[str, Any]],
    kpt_records: list[dict[str, Any]],
    fig_path: str | Path,
    threshold_meV: float = 1.0,
) -> Path:
    """Plot 2x2 QE DFT convergence curves (dE and wall-clock cost vs ecutwfc & kpts)."""
    out_path = Path(fig_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=180)

    if ecut_records:
        ecuts = [r["ecutwfc_ry"] for r in ecut_records]
        de_ecut = [r["delta_e_meV_atom"] for r in ecut_records]
        t_ecut = [r["elapsed_s"] for r in ecut_records]

        axes[0, 0].axhspan(-threshold_meV, threshold_meV, color="#2ca02c", alpha=0.14, label=f"±{threshold_meV:.1f} meV/atom")
        axes[0, 0].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        axes[0, 0].plot(ecuts, de_ecut, "o-", color="#1f77b4", linewidth=2.0, markersize=6)
        axes[0, 0].set_xlabel("Wavefunction Cutoff `ecutwfc` (Ry)")
        axes[0, 0].set_ylabel(r"$\Delta E$ vs Finest Cutoff (meV/atom)")
        axes[0, 0].set_title("Si Cutoff Energy Convergence")
        axes[0, 0].legend(loc="best", frameon=True)
        axes[0, 0].grid(alpha=0.25)

        axes[1, 0].plot(ecuts, t_ecut, "s-", color="#ff7f0e", linewidth=2.0, markersize=6)
        for x, y, r in zip(ecuts, t_ecut, ecut_records):
            if r.get("n_scf_iters") is not None:
                axes[1, 0].annotate(f"{r['n_scf_iters']} it", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        axes[1, 0].set_xlabel("Wavefunction Cutoff `ecutwfc` (Ry)")
        axes[1, 0].set_ylabel("SCF Wall Time (s)")
        axes[1, 0].set_title("Cutoff Computational Cost")
        axes[1, 0].grid(alpha=0.25)

    if kpt_records:
        k_vals = [r["k_grid"] for r in kpt_records]
        k_labels = [r["kpts"] for r in kpt_records]
        de_k = [r["delta_e_meV_atom"] for r in kpt_records]
        t_k = [r["elapsed_s"] for r in kpt_records]

        axes[0, 1].axhspan(-threshold_meV, threshold_meV, color="#2ca02c", alpha=0.14, label=f"±{threshold_meV:.1f} meV/atom")
        axes[0, 1].axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
        axes[0, 1].plot(k_vals, de_k, "o-", color="#d62728", linewidth=2.0, markersize=6)
        axes[0, 1].set_xticks(k_vals)
        axes[0, 1].set_xticklabels(k_labels)
        axes[0, 1].set_xlabel("Monkhorst-Pack k-point Grid")
        axes[0, 1].set_ylabel(r"$\Delta E$ vs Densest Grid (meV/atom)")
        axes[0, 1].set_title("Si k-Point Mesh Convergence")
        axes[0, 1].legend(loc="best", frameon=True)
        axes[0, 1].grid(alpha=0.25)

        axes[1, 1].plot(k_vals, t_k, "s-", color="#9467bd", linewidth=2.0, markersize=6)
        for x, y, r in zip(k_vals, t_k, kpt_records):
            if r.get("n_ibz_kpts") is not None:
                axes[1, 1].annotate(f"{r['n_ibz_kpts']} kpts", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        axes[1, 1].set_xticks(k_vals)
        axes[1, 1].set_xticklabels(k_labels)
        axes[1, 1].set_xlabel("Monkhorst-Pack k-point Grid")
        axes[1, 1].set_ylabel("SCF Wall Time (s)")
        axes[1, 1].set_title("k-Mesh Computational Cost (IBZ k-points)")
        axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def run_stage3_dft(
    cfg: dict[str, Any],
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3.4 Quantum ESPRESSO ecutwfc & kpts convergence sweeps on crystalline Si."""
    dft_cfg = cfg["dft"]
    out_dir = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else resolve_project_path(dft_cfg.get("output_dir", "outputs/stage3/dft"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    pw_command = resolve_pw_command(dft_cfg.get("pw_command"))
    pseudo_dir = resolve_project_path(dft_cfg.get("pseudo_dir", "data/pseudopotentials"))
    pseudo_file = str(dft_cfg.get("pseudopotential_file", "Si.pbe-n-kjpaw_psl.1.0.0.UPF"))
    pseudo_url = str(
        dft_cfg.get(
            "pseudopotential_url",
            "https://pseudopotentials.quantum-espresso.org/upf_files/Si.pbe-n-kjpaw_psl.1.0.0.UPF",
        )
    )
    pseudo_path = ensure_pseudopotential(pseudo_dir, pseudo_file, pseudo_url)

    st_cfg = dft_cfg["structure"]
    atoms = bulk(
        str(st_cfg.get("element", "Si")),
        crystalstructure=str(st_cfg.get("crystalstructure", "diamond")),
        a=float(st_cfg.get("a", 5.431)),
        cubic=bool(st_cfg.get("cubic", False)),
    )

    scf_cfg = dft_cfg.get("scf", {})
    conv_thr = float(scf_cfg.get("conv_thr", 1.0e-8))
    ecutrho_factor = float(scf_cfg.get("ecutrho_factor", 8.0))
    occupations = str(scf_cfg.get("occupations", "fixed"))
    omp_threads = int(dft_cfg.get("omp_num_threads", 4))
    thresh_meV = float(dft_cfg.get("convergence_threshold_meV_atom", 1.0))

    ecut_cfg = dft_cfg["ecutwfc_sweep"]
    fixed_kpts = tuple(int(k) for k in ecut_cfg.get("fixed_kpts", [6, 6, 6]))
    raw_ecut: list[dict[str, Any]] = []
    for ecut in ecut_cfg.get("values_ry", [20, 30, 40, 50, 60, 70, 80]):
        rec = run_single_qe_scf(
            atoms=atoms,
            pw_command=pw_command,
            pseudo_dir=pseudo_dir,
            pseudo_file=pseudo_file,
            run_dir=out_dir / "runs" / f"ecut_{int(ecut)}",
            ecutwfc_ry=float(ecut),
            ecutrho_factor=ecutrho_factor,
            kpts=fixed_kpts,
            conv_thr=conv_thr,
            occupations=occupations,
            omp_num_threads=omp_threads,
        )
        raw_ecut.append(rec)

    kpt_cfg = dft_cfg["kpts_sweep"]
    fixed_ecut = float(kpt_cfg.get("fixed_ecutwfc_ry", 50))
    raw_kpts: list[dict[str, Any]] = []
    for k in kpt_cfg.get("grids", [2, 4, 6, 8, 10]):
        k_int = int(k)
        rec = run_single_qe_scf(
            atoms=atoms,
            pw_command=pw_command,
            pseudo_dir=pseudo_dir,
            pseudo_file=pseudo_file,
            run_dir=out_dir / "runs" / f"kpts_{k_int}x{k_int}x{k_int}",
            ecutwfc_ry=fixed_ecut,
            ecutrho_factor=ecutrho_factor,
            kpts=(k_int, k_int, k_int),
            conv_thr=conv_thr,
            occupations=occupations,
            omp_num_threads=omp_threads,
        )
        raw_kpts.append(rec)

    ecut_records, rec_ecut = compute_convergence_deltas(raw_ecut, threshold_meV=thresh_meV)
    kpt_records, rec_kpt = compute_convergence_deltas(raw_kpts, threshold_meV=thresh_meV)

    pd.DataFrame(ecut_records).to_csv(out_dir / "ecutwfc_sweep.csv", index=False)
    pd.DataFrame(kpt_records).to_csv(out_dir / "kpts_sweep.csv", index=False)

    fig_path = plot_dft_convergence(
        ecut_records=ecut_records,
        kpt_records=kpt_records,
        fig_path=out_dir / "figures" / "si_dft_convergence.png",
        threshold_meV=thresh_meV,
    )

    summary = {
        "pw_command": pw_command,
        "pseudopotential": str(pseudo_path),
        "n_atoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "convergence_threshold_meV_atom": thresh_meV,
        "recommended_ecutwfc_ry": rec_ecut["ecutwfc_ry"] if rec_ecut else None,
        "recommended_kpts": rec_kpt["kpts"] if rec_kpt else None,
        "ecutwfc_sweep": ecut_records,
        "kpts_sweep": kpt_records,
        "figure_path": str(fig_path),
    }
    with (out_dir / "dft_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

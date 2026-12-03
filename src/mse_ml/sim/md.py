"""NVE energy-conservation and NVT molecular dynamics runners with .extxyz export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from ase import Atoms, units
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.md.langevin import Langevin
from ase.md.nose_hoover_chain import NoseHooverChainNVT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet

from mse_ml.config import resolve_project_path
from mse_ml.sim.analysis import analyze_stage3_md
from mse_ml.sim.relax import build_mace_calculator
from mse_ml.sim.structures import (
    build_bulk_supercell,
    build_li3ocl_supercell,
    make_li3ocl_schottky_defect,
    make_vacancy_defect,
)


def _make_extxyz_snapshot(
    atoms: Atoms,
    step: int,
    time_ps: float,
    e_pot: float,
    e_kin: float,
    temp_K: float,
    forces: np.ndarray,
) -> Atoms:
    """Create a detached frame holding energy/forces via SinglePointCalculator for OVITO and MACE."""
    snap = Atoms(
        symbols=atoms.get_chemical_symbols(),
        positions=atoms.get_positions(),
        cell=atoms.get_cell(),
        pbc=atoms.get_pbc(),
    )
    snap.calc = SinglePointCalculator(
        snap,
        energy=float(e_pot),
        forces=np.asarray(forces, dtype=float),
    )
    snap.info["step"] = int(step)
    snap.info["time_ps"] = float(time_ps)
    snap.info["temperature_K"] = float(temp_K)
    snap.info["kinetic_energy_eV"] = float(e_kin)
    snap.info["total_energy_eV"] = float(e_pot + e_kin)
    return snap


def _run_md_loop(
    work: Atoms,
    dyn,
    output_dir: Path,
    name: str,
    timestep_fs: float,
    steps: int,
    log_interval: int,
) -> tuple[pd.DataFrame, Path, Path, float]:
    """Run an ASE MD dynamics object, logging thermo CSV and .extxyz snapshots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    traj_path = output_dir / f"{name}.extxyz"
    csv_path = output_dir / f"{name}_thermo.csv"
    if traj_path.exists():
        traj_path.unlink()

    thermo_rows: list[dict[str, float | int]] = []
    n_atoms = len(work)

    def _observer() -> None:
        step = int(dyn.nsteps)
        time_ps = step * float(timestep_fs) / 1000.0
        e_pot = float(work.get_potential_energy())
        forces = work.get_forces()
        if not np.isfinite(e_pot) or not np.all(np.isfinite(forces)):
            raise RuntimeError(f"MD diverged at step {step} in {name!r} (non-finite energy/forces).")
        e_kin = float(work.get_kinetic_energy())
        temp_K = float(work.get_temperature())
        e_tot = e_pot + e_kin

        thermo_rows.append(
            {
                "step": step,
                "time_ps": round(time_ps, 6),
                "temperature_K": round(temp_K, 4),
                "e_pot_eV": e_pot,
                "e_kin_eV": e_kin,
                "e_tot_eV": e_tot,
                "e_pot_per_atom_eV": e_pot / n_atoms,
                "e_kin_per_atom_eV": e_kin / n_atoms,
                "e_tot_per_atom_eV": e_tot / n_atoms,
            }
        )
        snap = _make_extxyz_snapshot(
            work,
            step=step,
            time_ps=time_ps,
            e_pot=e_pot,
            e_kin=e_kin,
            temp_K=temp_K,
            forces=forces,
        )
        ase_write(str(traj_path), snap, format="extxyz", append=True)

    dyn.attach(_observer, interval=int(log_interval))
    t0 = time.perf_counter()
    dyn.run(int(steps))
    elapsed = time.perf_counter() - t0

    df = pd.DataFrame(thermo_rows)
    df.to_csv(csv_path, index=False)
    return df, traj_path, csv_path, elapsed


def run_nve_md(
    atoms: Atoms,
    calculator,
    output_dir: str | Path,
    name: str = "cu_nve",
    init_temperature_K: float = 600.0,
    timestep_fs: float = 1.0,
    steps: int = 2000,
    log_interval: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run VelocityVerlet NVE MD and report total energy drift and fluctuation ratios."""
    work = atoms.copy()
    work.calc = calculator
    rng = np.random.default_rng(int(seed))
    MaxwellBoltzmannDistribution(work, temperature_K=float(init_temperature_K), force_temp=True, rng=rng)
    Stationary(work)

    dyn = VelocityVerlet(work, timestep=float(timestep_fs) * units.fs)
    df, traj_path, csv_path, elapsed = _run_md_loop(
        work=work,
        dyn=dyn,
        output_dir=Path(output_dir),
        name=name,
        timestep_fs=timestep_fs,
        steps=steps,
        log_interval=log_interval,
    )

    t_ps = df["time_ps"].to_numpy()
    e_tot_pa = df["e_tot_per_atom_eV"].to_numpy()
    e_pot_pa = df["e_pot_per_atom_eV"].to_numpy()
    slope_eV_per_ps = float(np.polyfit(t_ps, e_tot_pa, 1)[0]) if len(t_ps) >= 2 else 0.0
    std_etot_meV = float(np.std(e_tot_pa) * 1e3)
    ptp_etot_meV = float(np.ptp(e_tot_pa) * 1e3)
    std_epot_meV = float(np.std(e_pot_pa) * 1e3)
    fluct_ratio = std_etot_meV / std_epot_meV if std_epot_meV > 1e-12 else 0.0
    mean_t = float(np.mean(df["temperature_K"].to_numpy()[len(df) // 2 :]))

    return {
        "name": name,
        "n_atoms": len(work),
        "steps": int(steps),
        "timestep_fs": float(timestep_fs),
        "log_interval": int(log_interval),
        "n_frames": int(len(df)),
        "init_temperature_K": float(init_temperature_K),
        "mean_temperature_K": round(mean_t, 2),
        "drift_meV_per_atom_ps": round(slope_eV_per_ps * 1e3, 6),
        "std_etot_meV_per_atom": round(std_etot_meV, 6),
        "ptp_etot_meV_per_atom": round(ptp_etot_meV, 6),
        "std_epot_meV_per_atom": round(std_epot_meV, 6),
        "energy_fluct_ratio": round(fluct_ratio, 6),
        "elapsed_s": round(elapsed, 3),
        "traj_path": str(traj_path),
        "thermo_csv_path": str(csv_path),
    }


def run_nvt_md(
    atoms: Atoms,
    calculator,
    output_dir: str | Path,
    name: str,
    temperature_K: float,
    thermostat: str = "nose_hoover",
    tdamp_fs: float = 100.0,
    friction_per_fs: float = 0.01,
    timestep_fs: float = 1.0,
    steps: int = 6000,
    log_interval: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Run NVT MD with Nose-Hoover Chain or Langevin thermostat and save .extxyz trajectory."""
    work = atoms.copy()
    work.calc = calculator
    rng = np.random.default_rng(int(seed))
    MaxwellBoltzmannDistribution(work, temperature_K=float(temperature_K), force_temp=True, rng=rng)
    Stationary(work)

    therm_key = thermostat.strip().lower()
    if therm_key == "nose_hoover":
        dyn = NoseHooverChainNVT(
            work,
            timestep=float(timestep_fs) * units.fs,
            temperature_K=float(temperature_K),
            tdamp=float(tdamp_fs) * units.fs,
        )
    elif therm_key == "langevin":
        dyn = Langevin(
            work,
            timestep=float(timestep_fs) * units.fs,
            temperature_K=float(temperature_K),
            friction=float(friction_per_fs) / units.fs,
            fixcm=True,
            rng=rng,
        )
    else:
        raise ValueError(f"Unsupported thermostat={thermostat!r}; expected 'nose_hoover' or 'langevin'.")

    df, traj_path, csv_path, elapsed = _run_md_loop(
        work=work,
        dyn=dyn,
        output_dir=Path(output_dir),
        name=name,
        timestep_fs=timestep_fs,
        steps=steps,
        log_interval=log_interval,
    )

    half = len(df) // 2
    mean_t = float(np.mean(df["temperature_K"].to_numpy()[half:]))
    mean_epot = float(np.mean(df["e_pot_per_atom_eV"].to_numpy()[half:]))

    return {
        "name": name,
        "n_atoms": len(work),
        "thermostat": therm_key,
        "target_temperature_K": float(temperature_K),
        "mean_temperature_K": round(mean_t, 2),
        "mean_epot_per_atom_eV": round(mean_epot, 6),
        "steps": int(steps),
        "timestep_fs": float(timestep_fs),
        "log_interval": int(log_interval),
        "n_frames": int(len(df)),
        "elapsed_s": round(elapsed, 3),
        "traj_path": str(traj_path),
        "thermo_csv_path": str(csv_path),
    }


def _resolve_starting_atoms(system_name: str, relax_dir: Path, cfg: dict[str, Any]) -> Atoms:
    struct_cfg = cfg["structures"]
    key = system_name.strip().lower()
    relaxed_map = {
        "cu_bulk": relax_dir / "cu_bulk_relaxed.extxyz",
        "cu_vacancy": relax_dir / "cu_vacancy_relaxed.extxyz",
        "li3ocl_schottky": relax_dir / "li3ocl_schottky_relaxed.extxyz",
    }
    if key in relaxed_map and relaxed_map[key].exists():
        atoms = ase_read(str(relaxed_map[key]))
        atoms.calc = None
        return atoms

    if key in relaxed_map:
        print(
            f"[Warn] Relaxed structure {relaxed_map[key]} not found; building unrelaxed {key!r} from config.",
            flush=True,
        )

    cu_cfg = struct_cfg["cu_bulk"]
    if key == "cu_bulk":
        return build_bulk_supercell(
            element=str(cu_cfg.get("element", "Cu")),
            crystalstructure=str(cu_cfg.get("crystalstructure", "fcc")),
            a=float(cu_cfg.get("a", 3.615)),
            cubic=bool(cu_cfg.get("cubic", True)),
            supercell=tuple(int(x) for x in cu_cfg.get("supercell", [3, 3, 3])),
        )
    if key == "cu_vacancy":
        cu_bulk = build_bulk_supercell(
            element=str(cu_cfg.get("element", "Cu")),
            crystalstructure=str(cu_cfg.get("crystalstructure", "fcc")),
            a=float(cu_cfg.get("a", 3.615)),
            cubic=bool(cu_cfg.get("cubic", True)),
            supercell=tuple(int(x) for x in cu_cfg.get("supercell", [3, 3, 3])),
        )
        vac, _, _ = make_vacancy_defect(cu_bulk)
        return vac

    li_cfg = struct_cfg["li3ocl_bulk"]
    li_bulk = build_li3ocl_supercell(
        a=float(li_cfg.get("a", 3.91)),
        supercell=tuple(int(x) for x in li_cfg.get("supercell", [3, 3, 3])),
    )
    if key == "li3ocl_bulk":
        return li_bulk
    if key == "li3ocl_schottky":
        n_pairs = int(struct_cfg.get("li3ocl_schottky", {}).get("n_pairs", 2))
        return make_li3ocl_schottky_defect(li_bulk, n_pairs=n_pairs)

    raise ValueError(f"Unknown MD starting system={system_name!r}.")


def run_stage3_md(
    cfg: dict[str, Any],
    calculator_nve=None,
    calculator_nvt=None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 3.2 NVE conservation check, NVT multi-temperature MD, and trajectory analysis."""
    md_cfg = cfg["md"]
    out_dir = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else resolve_project_path(md_cfg.get("output_dir", "outputs/stage3/md"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    relax_dir = resolve_project_path(cfg.get("relaxation", {}).get("output_dir", "outputs/stage3/relax"))

    seed = int(cfg.get("seed", 42))
    mace_cfg = cfg.get("mace", {})
    nve_cfg = md_cfg.get("nve", {})
    nvt_cfg = md_cfg["nvt"]
    run_nve = bool(nve_cfg.get("enabled", True))

    nve_dtype = str(nve_cfg.get("dtype", cfg.get("dtype", "float32")))
    nvt_dtype = str(nvt_cfg.get("dtype", cfg.get("dtype", "float32")))

    if run_nve and calculator_nve is None:
        calculator_nve = build_mace_calculator(
            model=str(mace_cfg.get("model", "small")),
            device=str(cfg.get("device", "auto")),
            dtype=nve_dtype,
            dispersion=bool(mace_cfg.get("dispersion", False)),
        )
    if calculator_nvt is None:
        if run_nve and nvt_dtype == nve_dtype:
            calculator_nvt = calculator_nve
        else:
            calculator_nvt = build_mace_calculator(
                model=str(mace_cfg.get("model", "small")),
                device=str(cfg.get("device", "auto")),
                dtype=nvt_dtype,
                dispersion=bool(mace_cfg.get("dispersion", False)),
            )

    nve_res: dict[str, Any] | None = None
    if run_nve:
        nve_system = str(nve_cfg.get("system", "cu_bulk"))
        nve_atoms = _resolve_starting_atoms(nve_system, relax_dir, cfg)
        nve_res = run_nve_md(
            atoms=nve_atoms,
            calculator=calculator_nve,
            output_dir=out_dir,
            name=f"{nve_system}_nve",
            init_temperature_K=float(nve_cfg.get("init_temperature_K", 600.0)),
            timestep_fs=float(nve_cfg.get("timestep_fs", 1.0)),
            steps=int(nve_cfg.get("steps", 2000)),
            log_interval=int(nve_cfg.get("log_interval", 10)),
            seed=seed,
        )

    nvt_system = str(nvt_cfg.get("system", "li3ocl_schottky"))
    nvt_atoms = _resolve_starting_atoms(nvt_system, relax_dir, cfg)
    nvt_runs: list[dict[str, Any]] = []
    for idx, temp_K in enumerate(nvt_cfg.get("temperatures_K", [300.0, 800.0])):
        t_float = float(temp_K)
        run_res = run_nvt_md(
            atoms=nvt_atoms,
            calculator=calculator_nvt,
            output_dir=out_dir,
            name=f"{nvt_system}_nvt_{int(round(t_float))}K",
            temperature_K=t_float,
            thermostat=str(nvt_cfg.get("thermostat", "nose_hoover")),
            tdamp_fs=float(nvt_cfg.get("tdamp_fs", 100.0)),
            friction_per_fs=float(nvt_cfg.get("friction_per_fs", 0.01)),
            timestep_fs=float(nvt_cfg.get("timestep_fs", 1.0)),
            steps=int(nvt_cfg.get("steps", 6000)),
            log_interval=int(nvt_cfg.get("log_interval", 10)),
            seed=seed + idx + 1,
        )
        nvt_runs.append(run_res)

    md_summary = {
        "nve": nve_res,
        "nvt_runs": nvt_runs,
    }
    with (out_dir / "md_summary.json").open("w", encoding="utf-8") as f:
        json.dump(md_summary, f, indent=2)

    analysis_summary = analyze_stage3_md(cfg, md_dir=out_dir)
    return {
        "md_summary": md_summary,
        "analysis": analysis_summary,
    }

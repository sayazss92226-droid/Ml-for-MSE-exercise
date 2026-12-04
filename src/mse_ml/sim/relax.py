"""uMLIP (MACE-MP) calculator factory, BFGS/FIRE relaxation, and vacancy formation energy."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.filters import FrechetCellFilter
from ase.io import write as ase_write
from ase.optimize import BFGS, FIRE
from pymatgen.io.ase import AseAtomsAdaptor

from mse_ml.config import resolve_device, resolve_project_path
from mse_ml.sim.structures import (
    build_bulk_supercell,
    build_li3ocl_supercell,
    export_cif,
    make_li3ocl_schottky_defect,
    make_vacancy_defect,
)


@dataclass
class RelaxationResult:
    """Summary metrics from an ASE structural optimization run."""

    name: str
    formula: str
    n_atoms: int
    converged: bool
    steps: int
    initial_energy_eV: float
    final_energy_eV: float
    energy_per_atom_eV: float
    initial_fmax_eV_ang: float
    final_fmax_eV_ang: float
    volume_init_ang3: float
    volume_final_ang3: float
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_mace_calculator(
    model: str = "small",
    device: str = "auto",
    dtype: str = "float32",
    dispersion: bool = False,
):
    """Instantiate a MACECalculator from a local .model checkpoint or MACE-MP foundation model."""
    from mace.calculators import MACECalculator, mace_mp

    dev = resolve_device(device)
    model_path = Path(str(model)).expanduser()
    if model_path.exists():
        return MACECalculator(
            model_paths=str(model_path),
            device=str(dev),
            default_dtype=str(dtype),
        )
    return mace_mp(
        model=str(model),
        device=str(dev),
        default_dtype=str(dtype),
        dispersion=bool(dispersion),
    )


def _snapshot_with_singlepoint(work: Atoms, energy: float, forces: np.ndarray, stress: np.ndarray | None) -> Atoms:
    """Create a detached Atoms copy storing evaluated energy, forces, and stress via SinglePointCalculator."""
    snap = Atoms(
        symbols=work.get_chemical_symbols(),
        positions=work.get_positions(),
        cell=work.get_cell(),
        pbc=work.get_pbc(),
    )
    snap.info.update(work.info)
    if work.constraints:
        snap.set_constraint([c.copy() for c in work.constraints])
    sp_kwargs: dict[str, Any] = {
        "energy": float(energy),
        "forces": np.asarray(forces, dtype=float),
    }
    if stress is not None:
        sp_kwargs["stress"] = np.asarray(stress, dtype=float)
    snap.calc = SinglePointCalculator(snap, **sp_kwargs)
    return snap


def relax_structure(
    atoms: Atoms,
    calculator,
    name: str,
    optimizer: str = "BFGS",
    fmax: float = 0.02,
    max_steps: int = 200,
    relax_cell: bool = False,
    logfile: str | Path | None = None,
) -> tuple[Atoms, RelaxationResult]:
    """Relax atomic positions (and optionally cell via FrechetCellFilter) using BFGS or FIRE."""
    work = atoms.copy()
    work.calc = calculator

    t0 = time.perf_counter()
    vol_init = float(work.get_volume())
    e_init = float(work.get_potential_energy())
    f_init = work.get_forces()
    fmax_init = float(np.linalg.norm(f_init, axis=1).max())

    target = FrechetCellFilter(work) if relax_cell else work
    opt_key = optimizer.strip().upper()
    log_arg = str(logfile) if logfile is not None else None
    if opt_key == "BFGS":
        opt = BFGS(target, logfile=log_arg)
    elif opt_key == "FIRE":
        opt = FIRE(target, logfile=log_arg)
    else:
        raise ValueError(f"Unsupported optimizer={optimizer!r}; expected 'BFGS' or 'FIRE'.")

    opt.run(fmax=float(fmax), steps=int(max_steps))

    vol_final = float(work.get_volume())
    e_final = float(work.get_potential_energy())
    f_final = work.get_forces()
    fmax_final = float(np.linalg.norm(f_final, axis=1).max())
    try:
        stress_final = work.get_stress()
    except Exception:
        stress_final = None
    elapsed = time.perf_counter() - t0

    relaxed_snap = _snapshot_with_singlepoint(work, e_final, f_final, stress_final)
    formula = AseAtomsAdaptor.get_structure(relaxed_snap).composition.formula

    result = RelaxationResult(
        name=name,
        formula=formula,
        n_atoms=len(relaxed_snap),
        converged=bool(fmax_final <= float(fmax)),
        steps=int(opt.nsteps),
        initial_energy_eV=round(e_init, 6),
        final_energy_eV=round(e_final, 6),
        energy_per_atom_eV=round(e_final / len(relaxed_snap), 6),
        initial_fmax_eV_ang=round(fmax_init, 6),
        final_fmax_eV_ang=round(fmax_final, 6),
        volume_init_ang3=round(vol_init, 6),
        volume_final_ang3=round(vol_final, 6),
        elapsed_s=round(elapsed, 3),
    )
    return relaxed_snap, result


def compute_cu_vacancy_formation_energy(
    cu_bulk: Atoms,
    calculator,
    optimizer: str = "BFGS",
    fmax: float = 0.02,
    max_steps: int = 200,
    relax_bulk_cell: bool = True,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Relax equilibrium Cu bulk, carve a monovacancy, relax at fixed volume, and compute E_v^f."""
    bulk_log = (log_dir / "cu_bulk_relax.log") if log_dir is not None else None
    cu_bulk_relaxed, bulk_res = relax_structure(
        cu_bulk,
        calculator=calculator,
        name="cu_bulk_3x3x3",
        optimizer=optimizer,
        fmax=fmax,
        max_steps=max_steps,
        relax_cell=relax_bulk_cell,
        logfile=bulk_log,
    )

    cu_vac, vac_idx, _ = make_vacancy_defect(cu_bulk_relaxed)
    vac_log = (log_dir / "cu_vacancy_relax.log") if log_dir is not None else None
    cu_vac_relaxed, vac_res = relax_structure(
        cu_vac,
        calculator=calculator,
        name="cu_vacancy_3x3x3",
        optimizer=optimizer,
        fmax=fmax,
        max_steps=max_steps,
        relax_cell=False,
        logfile=vac_log,
    )

    n_bulk = bulk_res.n_atoms
    e_ref_vac = ((n_bulk - 1) / n_bulk) * bulk_res.final_energy_eV
    e_vac_unrelaxed = vac_res.initial_energy_eV - e_ref_vac
    e_vac_relaxed = vac_res.final_energy_eV - e_ref_vac
    relaxation_gain = e_vac_relaxed - e_vac_unrelaxed

    supercell = tuple(int(x) for x in cu_bulk.info.get("supercell", (3, 3, 3)))
    a_init = float(cu_bulk.cell.lengths()[0] / supercell[0])
    a_eq = float(cu_bulk_relaxed.cell.lengths()[0] / supercell[0])

    return {
        "bulk_atoms": cu_bulk_relaxed,
        "vac_atoms": cu_vac_relaxed,
        "bulk_result": bulk_res,
        "vac_result": vac_res,
        "removed_index": int(vac_idx),
        "a_init_ang": round(a_init, 6),
        "a_eq_ang": round(a_eq, 6),
        "e_vac_unrelaxed_eV": round(float(e_vac_unrelaxed), 6),
        "e_vac_relaxed_eV": round(float(e_vac_relaxed), 6),
        "relaxation_gain_eV": round(float(relaxation_gain), 6),
    }


def run_stage3_relaxation(
    cfg: dict[str, Any],
    calculator=None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 3.2 structural relaxation, Cu vacancy energy check, and Li3OCl MD pre-relaxation."""
    relax_cfg = cfg["relaxation"]
    struct_cfg = cfg["structures"]
    out_dir = (
        resolve_project_path(output_dir)
        if output_dir is not None
        else resolve_project_path(relax_cfg.get("output_dir", "outputs/stage3/relax"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if calculator is None:
        mace_cfg = cfg.get("mace", {})
        calculator = build_mace_calculator(
            model=str(mace_cfg.get("model", "small")),
            device=str(cfg.get("device", "auto")),
            dtype=str(cfg.get("dtype", "float32")),
            dispersion=bool(mace_cfg.get("dispersion", False)),
        )

    cu_cfg = struct_cfg["cu_bulk"]
    cu_bulk = build_bulk_supercell(
        element=str(cu_cfg.get("element", "Cu")),
        crystalstructure=str(cu_cfg.get("crystalstructure", "fcc")),
        a=float(cu_cfg.get("a", 3.615)),
        cubic=bool(cu_cfg.get("cubic", True)),
        supercell=tuple(int(x) for x in cu_cfg.get("supercell", [3, 3, 3])),
    )

    cu_out = compute_cu_vacancy_formation_energy(
        cu_bulk=cu_bulk,
        calculator=calculator,
        optimizer=str(relax_cfg.get("optimizer", "BFGS")),
        fmax=float(relax_cfg.get("fmax", 0.02)),
        max_steps=int(relax_cfg.get("max_steps", 200)),
        relax_bulk_cell=bool(relax_cfg.get("relax_bulk_cell", True)),
        log_dir=out_dir,
    )

    ase_write(str(out_dir / "cu_bulk_relaxed.extxyz"), cu_out["bulk_atoms"], format="extxyz")
    export_cif(cu_out["bulk_atoms"], out_dir / "cu_bulk_relaxed.cif")
    ase_write(str(out_dir / "cu_vacancy_relaxed.extxyz"), cu_out["vac_atoms"], format="extxyz")
    export_cif(cu_out["vac_atoms"], out_dir / "cu_vacancy_relaxed.cif")

    summary: dict[str, Any] = {
        "mace_model": str(cfg.get("mace", {}).get("model", "small")),
        "dtype": str(cfg.get("dtype", "float32")),
        "cu_bulk": cu_out["bulk_result"].to_dict(),
        "cu_vacancy": cu_out["vac_result"].to_dict(),
        "cu_vacancy_metrics": {
            "removed_index": cu_out["removed_index"],
            "a_init_ang": cu_out["a_init_ang"],
            "a_eq_ang": cu_out["a_eq_ang"],
            "e_vac_unrelaxed_eV": cu_out["e_vac_unrelaxed_eV"],
            "e_vac_relaxed_eV": cu_out["e_vac_relaxed_eV"],
            "relaxation_gain_eV": cu_out["relaxation_gain_eV"],
        },
    }

    schottky_cfg = struct_cfg.get("li3ocl_schottky", {})
    if bool(relax_cfg.get("relax_li3ocl_for_md", True)) and bool(schottky_cfg.get("enabled", True)):
        li_cfg = struct_cfg["li3ocl_bulk"]
        li_bulk = build_li3ocl_supercell(
            a=float(li_cfg.get("a", 3.91)),
            supercell=tuple(int(x) for x in li_cfg.get("supercell", [3, 3, 3])),
        )
        li_schottky = make_li3ocl_schottky_defect(
            li_bulk,
            n_pairs=int(schottky_cfg.get("n_pairs", 2)),
        )
        li_relaxed, li_res = relax_structure(
            li_schottky,
            calculator=calculator,
            name="li3ocl_schottky_3x3x3",
            optimizer=str(relax_cfg.get("optimizer", "BFGS")),
            fmax=float(relax_cfg.get("li3ocl_fmax", 0.05)),
            max_steps=int(relax_cfg.get("li3ocl_max_steps", 150)),
            relax_cell=False,
            logfile=out_dir / "li3ocl_schottky_relax.log",
        )
        ase_write(str(out_dir / "li3ocl_schottky_relaxed.extxyz"), li_relaxed, format="extxyz")
        export_cif(li_relaxed, out_dir / "li3ocl_schottky_relaxed.cif")
        summary["li3ocl_schottky"] = li_res.to_dict()

    with (out_dir / "relaxation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary

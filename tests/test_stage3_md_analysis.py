"""Offline pytest suite for Stage 3.2: PBC unwrapping, MSD Einstein fit, EMT relax/MD, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.io import read as ase_read

from mse_ml.sim import (
    compute_cu_vacancy_formation_energy,
    compute_msd_and_diffusion,
    compute_rdf,
    plot_stage3_md_analysis,
    run_nve_md,
    run_nvt_md,
    unwrap_trajectory,
)


def test_unwrap_trajectory_recovers_pbc_crossings() -> None:
    box_l = 10.0
    n_frames = 60
    dx = 0.4  # crosses boundary (10 A) every 25 frames
    frames: list[Atoms] = []
    for t in range(n_frames):
        x0_wrapped = (1.0 + t * dx) % box_l
        x1_wrapped = (9.0 - t * dx) % box_l
        frames.append(
            Atoms(
                "Cu2",
                positions=[[x0_wrapped, 2.0, 3.0], [x1_wrapped, 5.0, 7.0]],
                cell=[box_l, box_l, box_l],
                pbc=True,
            )
        )

    r_no_com = unwrap_trajectory(frames, remove_com_drift=False)
    assert r_no_com.shape == (n_frames, 2, 3)
    expected_x0 = 1.0 + np.arange(n_frames) * dx
    expected_x1 = 9.0 - np.arange(n_frames) * dx
    assert np.allclose(r_no_com[:, 0, 0], expected_x0, atol=1e-10)
    assert np.allclose(r_no_com[:, 1, 0], expected_x1, atol=1e-10)

    # Symmetric equal-mass motion has zero COM velocity; with rigid drift added, COM removal cancels it.
    drifted_frames = []
    for t, f in enumerate(frames):
        pos = f.get_positions().copy()
        pos[:, 1] = (pos[:, 1] + 0.35 * t) % box_l
        drifted_frames.append(
            Atoms("Cu2", positions=pos, cell=[box_l, box_l, box_l], pbc=True)
        )
    r_com_removed = unwrap_trajectory(drifted_frames, remove_com_drift=True)
    assert np.allclose(r_com_removed[:, 0, 1], 2.0, atol=1e-10)
    assert np.allclose(r_com_removed[:, 1, 1], 5.0, atol=1e-10)


def test_msd_einstein_fit_matches_known_diffusion() -> None:
    rng = np.random.default_rng(123)
    box_l = 10.0
    n_li = 200
    n_o = 50
    n_frames = 120
    dt_ps = 0.05
    sigma = 0.25  # A per axis per step -> D_true = sigma^2 / (2 * dt_ps) * 1e-4 cm^2/s

    symbols = ["Li"] * n_li + ["O"] * n_o
    pos = rng.uniform(0.0, box_l, size=(n_li + n_o, 3))
    frames: list[Atoms] = []
    for _ in range(n_frames):
        frames.append(Atoms(symbols=symbols, positions=pos % box_l, cell=[box_l, box_l, box_l], pbc=True))
        steps_li = rng.normal(0.0, sigma, size=(n_li, 3))
        steps_o = np.zeros((n_o, 3))
        pos = pos + np.vstack([steps_li, steps_o])

    res = compute_msd_and_diffusion(
        frames,
        dt_ps=dt_ps,
        species="Li",
        equilibration_ps=0.5,
        max_lag_frac=0.5,
        fit_start_frac=0.2,
        fit_end_frac=0.8,
        remove_com_drift=False,
    )
    d_true = (sigma**2) / (2.0 * dt_ps) * 1e-4
    assert res["species_used"] == "Li"
    assert res["n_selected_atoms"] == n_li
    assert res["r2"] > 0.99
    assert np.isclose(res["D_cm2_s"], d_true, rtol=0.12)


def test_emt_relax_vacancy_nve_nvt_and_plotting_end_to_end(tmp_path: Path) -> None:
    cu_2x2x2 = bulk("Cu", "fcc", a=3.615, cubic=True) * (2, 2, 2)
    cu_2x2x2.info["supercell"] = (2, 2, 2)
    calc = EMT()

    vac_out = compute_cu_vacancy_formation_energy(
        cu_bulk=cu_2x2x2,
        calculator=calc,
        optimizer="BFGS",
        fmax=0.02,
        max_steps=80,
        relax_bulk_cell=True,
    )
    assert vac_out["bulk_result"].converged
    assert vac_out["vac_result"].converged
    assert vac_out["e_vac_relaxed_eV"] > 0.5
    assert vac_out["relaxation_gain_eV"] <= 1e-4

    md_dir = tmp_path / "md"
    nve_res = run_nve_md(
        atoms=vac_out["bulk_atoms"],
        calculator=calc,
        output_dir=md_dir,
        name="cu_test_nve",
        init_temperature_K=400.0,
        timestep_fs=1.0,
        steps=40,
        log_interval=4,
        seed=7,
    )
    assert nve_res["n_frames"] == 11
    nve_frames = ase_read(nve_res["traj_path"], index=":")
    assert len(nve_frames) == 11
    assert nve_frames[0].get_forces().shape == (32, 3)
    assert abs(nve_res["drift_meV_per_atom_ps"]) < 5.0

    nvt_items = []
    for temp_K in (300.0, 600.0):
        nvt_res = run_nvt_md(
            atoms=vac_out["bulk_atoms"],
            calculator=calc,
            output_dir=md_dir,
            name=f"cu_test_nvt_{int(temp_K)}K",
            temperature_K=temp_K,
            thermostat="nose_hoover",
            tdamp_fs=50.0,
            timestep_fs=1.0,
            steps=60,
            log_interval=5,
            seed=11,
        )
        frames = ase_read(nvt_res["traj_path"], index=":")
        thermo_df = pd.read_csv(nvt_res["thermo_csv_path"])
        dt_ps = float(thermo_df["time_ps"].iloc[1] - thermo_df["time_ps"].iloc[0])
        rdf = compute_rdf(frames, dt_ps=dt_ps, rmax=3.5, nbins=60, equilibration_ps=0.01)
        msd = compute_msd_and_diffusion(frames, dt_ps=dt_ps, species="Cu", equilibration_ps=0.01)
        nvt_items.append(
            {
                "name": nvt_res["name"],
                "target_temperature_K": temp_K,
                "thermo_df": thermo_df,
                "rdf": rdf,
                "msd": msd,
            }
        )

    nve_df = pd.read_csv(nve_res["thermo_csv_path"])
    figs = plot_stage3_md_analysis(
        nve_thermo_df=nve_df,
        nve_metrics=nve_res,
        nvt_results=nvt_items,
        fig_dir=md_dir / "figures",
        equilibration_ps=0.01,
    )
    assert len(figs) == 3
    for fig_path in figs.values():
        p = Path(fig_path)
        assert p.exists() and p.stat().st_size > 1000

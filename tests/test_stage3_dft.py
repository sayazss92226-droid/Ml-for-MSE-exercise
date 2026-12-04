"""Offline pytest suite for Stage 3.4: QE pwo parser, convergence deltas, and DFT plotting."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mse_ml.sim import (
    compute_convergence_deltas,
    parse_qe_pwo_metadata,
    plot_dft_convergence,
)


def test_parse_qe_pwo_metadata(tmp_path: Path) -> None:
    pwo = tmp_path / "espresso.pwo"
    pwo.write_text(
        "\n".join(
            [
                "     Program PWSCF v.7.6 starts on  4Dec2026 at 10:00:00",
                "     number of k points=    16",
                "     iteration #  1     ecut=    50.00 Ry",
                "     total energy              =     -15.81234567 Ry",
                "     iteration #  5     ecut=    50.00 Ry",
                "!    total energy              =     -15.83456789 Ry",
                "     convergence has been achieved in   5 iterations",
            ]
        ),
        encoding="utf-8",
    )
    meta = parse_qe_pwo_metadata(pwo)
    assert meta["converged"] is True
    assert meta["n_scf_iters"] == 5
    assert meta["n_ibz_kpts"] == 16
    assert np.isclose(meta["total_energy_ry"], -15.83456789, atol=1e-8)


def test_compute_convergence_deltas_and_threshold() -> None:
    records = [
        {"ecutwfc_ry": 20.0, "energy_per_atom_eV": -107.6000},
        {"ecutwfc_ry": 30.0, "energy_per_atom_eV": -107.6850},
        {"ecutwfc_ry": 40.0, "energy_per_atom_eV": -107.6992},
        {"ecutwfc_ry": 50.0, "energy_per_atom_eV": -107.6998},
        {"ecutwfc_ry": 60.0, "energy_per_atom_eV": -107.7000},
    ]
    enriched, rec = compute_convergence_deltas(records, threshold_meV=1.0)
    assert len(enriched) == 5
    assert np.isclose(enriched[0]["delta_e_meV_atom"], 100.0, atol=1e-4)
    assert np.isclose(enriched[-1]["delta_e_meV_atom"], 0.0, atol=1e-4)
    assert rec is not None
    assert rec["ecutwfc_ry"] == 40.0


def test_plot_dft_convergence_generates_png(tmp_path: Path) -> None:
    ecut_records = [
        {"ecutwfc_ry": 20.0, "delta_e_meV_atom": 50.0, "elapsed_s": 0.8, "n_scf_iters": 5},
        {"ecutwfc_ry": 40.0, "delta_e_meV_atom": 1.2, "elapsed_s": 1.4, "n_scf_iters": 5},
        {"ecutwfc_ry": 60.0, "delta_e_meV_atom": 0.0, "elapsed_s": 2.1, "n_scf_iters": 5},
    ]
    kpt_records = [
        {"k_grid": 2, "kpts": "2x2x2", "delta_e_meV_atom": 25.0, "elapsed_s": 0.5, "n_ibz_kpts": 2},
        {"k_grid": 4, "kpts": "4x4x4", "delta_e_meV_atom": 0.8, "elapsed_s": 1.1, "n_ibz_kpts": 8},
        {"k_grid": 6, "kpts": "6x6x6", "delta_e_meV_atom": 0.0, "elapsed_s": 1.9, "n_ibz_kpts": 16},
    ]
    fig_path = plot_dft_convergence(ecut_records, kpt_records, tmp_path / "si_dft.png", threshold_meV=1.0)
    assert fig_path.exists() and fig_path.stat().st_size > 1000

"""Offline pytest suite for Stage 3.3: .extxyz contract, CLI command builder, metrics parser, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.io import read as ase_read
from ase.io import write as ase_write

from mse_ml.config import load_config
from mse_ml.sim import (
    build_mace_finetune_command,
    evaluate_calculator_on_extxyz,
    generate_toy_reference_dataset,
    parse_mace_training_metrics,
    plot_finetune_validation,
    validate_extxyz_contract,
)


def test_extxyz_generation_and_contract_validation(tmp_path: Path) -> None:
    ds_info = generate_toy_reference_dataset(
        output_dir=tmp_path,
        element="Cu",
        a=3.615,
        supercell=(2, 2, 2),
        n_train=4,
        n_valid=2,
        seed=42,
    )
    train_audit = validate_extxyz_contract(ds_info["train_path"])
    valid_audit = validate_extxyz_contract(ds_info["valid_path"])
    assert train_audit["n_frames"] == 4
    assert valid_audit["n_frames"] == 2
    assert train_audit["n_atoms_min"] == 32
    assert train_audit["force_rms_eV_ang"] > 0.0

    # Reject missing forces key
    frames = ase_read(ds_info["valid_path"], index=":")
    bad_frames = [f.copy() for f in frames]
    del bad_frames[0].arrays["REF_forces"]
    bad_path = tmp_path / "missing_forces.extxyz"
    ase_write(str(bad_path), bad_frames, format="extxyz")
    with pytest.raises(ValueError, match="REF_forces"):
        validate_extxyz_contract(bad_path)

    # Reject atomic overlap
    overlap = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]], cell=[10.0, 10.0, 10.0], pbc=True)
    overlap.info["REF_energy"] = 0.0
    overlap.arrays["REF_forces"] = np.zeros((2, 3))
    overlap_path = tmp_path / "overlap.extxyz"
    ase_write(str(overlap_path), overlap, format="extxyz")
    with pytest.raises(ValueError, match="overlap"):
        validate_extxyz_contract(overlap_path)


def test_finetune_command_and_metrics_parser(tmp_path: Path) -> None:
    cfg = load_config("configs/stage3_finetune.yaml")
    cmd = build_mace_finetune_command(
        train_path=tmp_path / "train.extxyz",
        valid_path=tmp_path / "valid.extxyz",
        work_dir=tmp_path,
        cfg=cfg,
        mace_bin="/usr/bin/mace_run_train",
    )
    assert cmd[0] == "/usr/bin/mace_run_train"
    assert "--multiheads_finetuning=False" in cmd
    assert "REF_energy" in cmd
    assert "REF_forces" in cmd
    assert "average" in cmd
    assert "--ema" in cmd

    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "cu_emt_ft_run-42_train.txt"
    records = [
        {"mode": "eval", "epoch": None, "loss": 2.1, "rmse_e_per_atom": 0.7, "rmse_f": 0.16},
        {"mode": "opt", "epoch": 0, "loss": 1.2},
        {"mode": "eval", "epoch": 0, "loss": 0.9, "rmse_e_per_atom": 0.015, "rmse_f": 0.120},
        {"mode": "eval", "epoch": 1, "loss": 0.4, "rmse_e_per_atom": 0.005, "rmse_f": 0.045},
    ]
    log_path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    parsed = parse_mace_training_metrics(results_dir, "cu_emt_ft")
    assert len(parsed) == 2
    assert parsed[0]["epoch"] == 0
    assert np.isclose(parsed[0]["rmse_f_meV_ang"], 120.0)
    assert np.isclose(parsed[1]["rmse_e_per_atom_meV"], 5.0)


def test_evaluate_and_plot_finetune_validation(tmp_path: Path) -> None:
    ds_info = generate_toy_reference_dataset(
        output_dir=tmp_path,
        element="Cu",
        a=3.615,
        supercell=(2, 2, 2),
        n_train=2,
        n_valid=3,
        seed=7,
    )
    valid_frames = ase_read(ds_info["valid_path"], index=":")
    exact_eval = evaluate_calculator_on_extxyz(valid_frames, EMT())
    assert exact_eval["force_rmse_meV_ang"] < 1e-6
    assert exact_eval["energy_shifted_rmse_meV_atom"] < 1e-6
    assert exact_eval["force_r2"] > 0.999999

    noisy_before = {
        **exact_eval,
        "force_rmse_meV_ang": 150.0,
        "f_pred": exact_eval["f_ref"] + 0.15,
    }
    history = [
        {"epoch": 0, "loss": 0.5, "rmse_e_per_atom_meV": 10.0, "rmse_f_meV_ang": 95.0},
        {"epoch": 1, "loss": 0.2, "rmse_e_per_atom_meV": 3.0, "rmse_f_meV_ang": 25.0},
    ]
    fig_path = plot_finetune_validation(history, noisy_before, exact_eval, tmp_path / "ft_val.png")
    assert fig_path.exists() and fig_path.stat().st_size > 1000

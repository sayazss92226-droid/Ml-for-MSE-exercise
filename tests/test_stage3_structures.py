"""Offline pytest suite for Stage 3.1: ASE/pymatgen crystal builders, auditing, and CIF export."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.io import read as ase_read
from pymatgen.core import Structure

from mse_ml.config import load_config
from mse_ml.sim import (
    audit_structure,
    build_bulk_supercell,
    build_fcc111_slab,
    build_li3ocl_supercell,
    build_stage3_structures,
    make_li3ocl_schottky_defect,
    make_substitutional_defect,
    make_vacancy_defect,
)


def test_cu_bulk_vacancy_substitutional_geometry() -> None:
    cu_bulk = build_bulk_supercell(element="Cu", crystalstructure="fcc", a=3.615, cubic=True, supercell=(3, 3, 3))
    bulk_audit = audit_structure(cu_bulk, name="cu_bulk_3x3x3")
    assert bulk_audit.n_atoms == 108
    assert bulk_audit.spacegroup_symbol == "Fm-3m"
    assert bulk_audit.spacegroup_number == 225
    assert np.isclose(bulk_audit.min_distance_ang, 3.615 / np.sqrt(2.0), atol=1e-3)
    assert np.isclose(bulk_audit.min_box_width_ang, 10.845, atol=1e-3)

    cu_vac, vac_idx, vac_pos = make_vacancy_defect(cu_bulk)
    assert len(cu_bulk) == 108
    assert len(cu_vac) == 107
    assert 0 <= vac_idx < 108
    assert vac_pos.shape == (3,)
    vac_audit = audit_structure(cu_vac, name="cu_vacancy_3x3x3")
    assert np.isclose(vac_audit.min_distance_ang, bulk_audit.min_distance_ang, atol=1e-3)

    cu_sub, sub_idx, host_sym = make_substitutional_defect(cu_bulk, dopant="Ni")
    assert len(cu_bulk) == 108
    assert len(cu_sub) == 108
    assert 0 <= sub_idx < 108
    assert host_sym == "Cu"
    counts = Counter(cu_sub.get_chemical_symbols())
    assert counts == {"Cu": 107, "Ni": 1}


def test_cu_111_slab_vacuum_and_constraints() -> None:
    slab = build_fcc111_slab(
        element="Cu",
        a=3.615,
        size=(3, 3, 5),
        total_vacuum=15.0,
        fix_bottom_layers=2,
    )
    slab_audit = audit_structure(slab, name="cu_111_slab", is_slab=True)
    assert slab_audit.n_atoms == 45
    assert slab_audit.pbc == (True, True, True)
    assert slab_audit.vacuum_gap_ang is not None
    assert np.isclose(slab_audit.vacuum_gap_ang, 15.0, atol=1e-3)
    assert slab_audit.n_fixed_atoms == 18


def test_li3ocl_antiperskovite_and_schottky_charge_neutrality() -> None:
    li_bulk = build_li3ocl_supercell(a=3.91, supercell=(3, 3, 3))
    bulk_audit = audit_structure(li_bulk, name="li3ocl_bulk_3x3x3")
    assert bulk_audit.n_atoms == 135
    assert bulk_audit.spacegroup_symbol == "Pm-3m"
    assert bulk_audit.spacegroup_number == 221
    assert np.isclose(bulk_audit.min_distance_ang, 3.91 / 2.0, atol=1e-3)

    li_schottky = make_li3ocl_schottky_defect(li_bulk, n_pairs=2)
    assert len(li_bulk) == 135
    assert len(li_schottky) == 131
    counts = Counter(li_schottky.get_chemical_symbols())
    assert counts == {"Li": 79, "O": 27, "Cl": 25}
    assert counts["Li"] * 1 + counts["O"] * (-2) + counts["Cl"] * (-1) == 0

    schottky_audit = audit_structure(li_schottky, name="li3ocl_schottky_3x3x3")
    assert schottky_audit.formula == "Li79 Cl25 O27"
    assert schottky_audit.min_distance_ang >= 1.5


def test_cif_export_roundtrip_and_overlap_guard(tmp_path: Path) -> None:
    cfg = load_config("configs/stage3_simulation.yaml")
    structures, audits = build_stage3_structures(cfg, export_dir=tmp_path)
    assert len(structures) == 6
    assert len(audits) == 6

    summary_path = tmp_path / "structures_summary.json"
    assert summary_path.exists()
    summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(summary_data) == 6

    for audit in audits:
        assert audit.cif_path is not None
        cif_file = Path(audit.cif_path)
        assert cif_file.exists()

        ase_loaded = ase_read(str(cif_file))
        pmg_loaded = Structure.from_file(str(cif_file))
        assert len(ase_loaded) == audit.n_atoms
        assert len(pmg_loaded) == audit.n_atoms
        assert np.allclose(ase_loaded.cell.lengths(), audit.cell_lengths_ang, atol=1e-4)

        re_audit = audit_structure(
            ase_loaded,
            name=f"{audit.name}_roundtrip",
            is_slab=(audit.vacuum_gap_ang is not None),
        )
        assert np.isclose(re_audit.min_distance_ang, audit.min_distance_ang, atol=1e-4)

    overlapping = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    with pytest.raises(ValueError, match="overlap"):
        audit_structure(overlapping, name="bad_overlap", min_distance_threshold=1.5)

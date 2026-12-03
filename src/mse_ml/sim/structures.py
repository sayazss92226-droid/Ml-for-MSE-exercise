"""ASE and pymatgen crystal structure builders, structural auditing, and CIF export."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111
from ase.constraints import FixAtoms
from pymatgen.core import Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter

from mse_ml.config import resolve_project_path

AMU_PER_ANG3_TO_G_CM3 = 1.66053906660


@dataclass
class StructureAudit:
    """Summary of geometric, symmetry, and simulation-readiness checks for a structure."""

    name: str
    formula: str
    n_atoms: int
    spacegroup_symbol: str
    spacegroup_number: int
    cell_lengths_ang: tuple[float, float, float]
    cell_angles_deg: tuple[float, float, float]
    volume_ang3: float
    density_g_cm3: float
    min_distance_ang: float
    min_box_width_ang: float
    pbc: tuple[bool, bool, bool]
    vacuum_gap_ang: float | None
    n_fixed_atoms: int
    cif_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert audit fields to JSON-serializable Python types."""
        data = asdict(self)
        data["cell_lengths_ang"] = [float(x) for x in self.cell_lengths_ang]
        data["cell_angles_deg"] = [float(x) for x in self.cell_angles_deg]
        data["pbc"] = [bool(x) for x in self.pbc]
        return data


def _find_center_atom_index(
    atoms: Atoms,
    species: str | None = None,
    target_frac: tuple[float, float, float] = (0.5, 0.5, 0.5),
) -> int:
    """Return the index of the atom closest (under MIC) to a target fractional coordinate."""
    symbols = atoms.get_chemical_symbols()
    candidates = [i for i, sym in enumerate(symbols) if species is None or sym == species]
    if not candidates:
        raise ValueError(f"No candidate atoms found for species={species!r}.")

    scaled = atoms.get_scaled_positions(wrap=True)[candidates]
    diff_frac = scaled - np.asarray(target_frac, dtype=float)
    diff_frac -= np.round(diff_frac)
    dists = np.linalg.norm(diff_frac @ atoms.cell.array, axis=1)
    return candidates[int(np.argmin(dists))]


def build_bulk_supercell(
    element: str = "Cu",
    crystalstructure: str = "fcc",
    a: float = 3.615,
    cubic: bool = True,
    supercell: tuple[int, int, int] = (3, 3, 3),
) -> Atoms:
    """Build a periodic bulk supercell using ASE."""
    unit = bulk(element, crystalstructure=crystalstructure, a=float(a), cubic=bool(cubic))
    atoms = unit.repeat(tuple(int(x) for x in supercell))
    atoms.info["structure_type"] = "bulk_supercell"
    atoms.info["supercell"] = tuple(int(x) for x in supercell)
    return atoms


def make_vacancy_defect(
    bulk_atoms: Atoms,
    remove_index: int | None = None,
    species: str | None = None,
) -> tuple[Atoms, int, np.ndarray]:
    """Create a neutral monovacancy supercell without mutating the input Atoms."""
    atoms = bulk_atoms.copy()
    idx = (
        int(remove_index)
        if remove_index is not None
        else _find_center_atom_index(atoms, species=species, target_frac=(0.5, 0.5, 0.5))
    )
    if not (0 <= idx < len(atoms)):
        raise IndexError(f"remove_index={idx} out of range for {len(atoms)} atoms.")

    removed_symbol = atoms[idx].symbol
    removed_pos = atoms.positions[idx].copy()
    del atoms[idx]

    atoms.info["structure_type"] = "vacancy_supercell"
    atoms.info["defect_type"] = "vacancy"
    atoms.info["removed_symbol"] = removed_symbol
    atoms.info["removed_index"] = idx
    atoms.info["removed_position"] = [float(x) for x in removed_pos]
    return atoms, idx, removed_pos


def make_substitutional_defect(
    bulk_atoms: Atoms,
    dopant: str = "Ni",
    replace_index: int | None = None,
    host_species: str | None = None,
) -> tuple[Atoms, int, str]:
    """Create a substitutional dopant supercell without mutating the input Atoms."""
    atoms = bulk_atoms.copy()
    idx = (
        int(replace_index)
        if replace_index is not None
        else _find_center_atom_index(atoms, species=host_species, target_frac=(0.5, 0.5, 0.5))
    )
    if not (0 <= idx < len(atoms)):
        raise IndexError(f"replace_index={idx} out of range for {len(atoms)} atoms.")

    host_symbol = atoms[idx].symbol
    atoms[idx].symbol = dopant

    atoms.info["structure_type"] = "substitutional_supercell"
    atoms.info["defect_type"] = "substitutional"
    atoms.info["host_symbol"] = host_symbol
    atoms.info["dopant"] = dopant
    atoms.info["replaced_index"] = idx
    return atoms, idx, host_symbol


def _cluster_z_layers(z_coords: np.ndarray, tol: float = 0.2) -> list[list[int]]:
    """Group atom indices into ordered bottom-to-top atomic layers by z coordinate."""
    order = np.argsort(z_coords)
    layers: list[list[int]] = []
    for idx in order:
        z_val = float(z_coords[idx])
        if not layers:
            layers.append([int(idx)])
            continue
        ref_z = float(np.mean([z_coords[i] for i in layers[-1]]))
        if abs(z_val - ref_z) <= tol:
            layers[-1].append(int(idx))
        else:
            layers.append([int(idx)])
    return layers


def build_fcc111_slab(
    element: str = "Cu",
    a: float = 3.615,
    size: tuple[int, int, int] = (3, 3, 5),
    total_vacuum: float = 15.0,
    fix_bottom_layers: int = 2,
) -> Atoms:
    """Build a 3D-periodic fcc(111) surface slab with exact total vacuum gap and fixed bottom layers."""
    if total_vacuum <= 0:
        raise ValueError("total_vacuum must be positive.")

    # ASE's fcc111(vacuum=x) pads x Angstrom on BOTH top and bottom of the slab.
    slab = fcc111(
        element,
        size=tuple(int(x) for x in size),
        a=float(a),
        vacuum=float(total_vacuum) / 2.0,
        periodic=True,
    )
    layers = _cluster_z_layers(slab.positions[:, 2], tol=0.2)
    if fix_bottom_layers < 0 or fix_bottom_layers > len(layers):
        raise ValueError(
            f"fix_bottom_layers={fix_bottom_layers} invalid for slab with {len(layers)} layers."
        )
    if fix_bottom_layers > 0:
        fixed_indices = [idx for layer in layers[:fix_bottom_layers] for idx in layer]
        slab.set_constraint(FixAtoms(indices=fixed_indices))

    slab.info["structure_type"] = "slab"
    slab.info["total_vacuum_ang"] = float(total_vacuum)
    slab.info["n_layers"] = len(layers)
    slab.info["fixed_layers"] = int(fix_bottom_layers)
    return slab


def build_li3ocl_supercell(
    a: float = 3.91,
    supercell: tuple[int, int, int] = (3, 3, 3),
) -> Atoms:
    """Build cubic anti-perovskite Li3OCl (Pm-3m) supercell via pymatgen + ASE."""
    lattice = Lattice.cubic(float(a))
    unit_struct = Structure(
        lattice,
        ["Cl", "O", "Li", "Li", "Li"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
    )
    unit_atoms = AseAtomsAdaptor.get_atoms(unit_struct)
    atoms = unit_atoms.repeat(tuple(int(x) for x in supercell))
    atoms.info["structure_type"] = "solid_electrolyte_bulk"
    atoms.info["supercell"] = tuple(int(x) for x in supercell)
    return atoms


def make_li3ocl_schottky_defect(bulk_atoms: Atoms, n_pairs: int = 2) -> Atoms:
    """Create charge-neutral (Li+ + Cl-) Schottky vacancy pairs in Li3OCl without mutating input."""
    if n_pairs < 1:
        raise ValueError("n_pairs must be >= 1.")

    atoms = bulk_atoms.copy()
    preset_targets: list[tuple[float, float, float]] | None = None
    if n_pairs == 1:
        preset_targets = [(0.5, 0.5, 0.5)]
    elif n_pairs == 2:
        preset_targets = [(0.25, 0.25, 0.25), (0.75, 0.75, 0.75)]

    removed_cl_fracs: list[np.ndarray] = []
    for pair_idx in range(n_pairs):
        symbols = atoms.get_chemical_symbols()
        cl_indices = [i for i, s in enumerate(symbols) if s == "Cl"]
        li_indices = [i for i, s in enumerate(symbols) if s == "Li"]
        if not cl_indices or not li_indices:
            raise ValueError("Insufficient Cl or Li atoms remaining to create Schottky pair.")

        if preset_targets is not None:
            cl_idx = _find_center_atom_index(atoms, species="Cl", target_frac=preset_targets[pair_idx])
        elif pair_idx == 0:
            cl_idx = _find_center_atom_index(atoms, species="Cl", target_frac=(0.5, 0.5, 0.5))
        else:
            scaled_all = atoms.get_scaled_positions(wrap=True)
            best_cl = cl_indices[0]
            best_min_dist = -1.0
            for cand in cl_indices:
                min_d = float("inf")
                for prev_frac in removed_cl_fracs:
                    df = scaled_all[cand] - prev_frac
                    df -= np.round(df)
                    d = float(np.linalg.norm(df @ atoms.cell.array))
                    if d < min_d:
                        min_d = d
                if min_d > best_min_dist:
                    best_min_dist = min_d
                    best_cl = cand
            cl_idx = best_cl

        removed_cl_fracs.append(atoms.get_scaled_positions(wrap=True)[cl_idx].copy())
        li_dists = atoms.get_distances(cl_idx, li_indices, mic=True)
        li_idx = li_indices[int(np.argmin(li_dists))]

        for idx in sorted((cl_idx, li_idx), reverse=True):
            del atoms[idx]

    counts = Counter(atoms.get_chemical_symbols())
    net_charge = counts.get("Li", 0) * 1 + counts.get("O", 0) * (-2) + counts.get("Cl", 0) * (-1)
    if net_charge != 0:
        raise ValueError(f"Schottky defect structure is not charge-neutral (net_charge={net_charge}).")

    atoms.info["structure_type"] = "solid_electrolyte_schottky"
    atoms.info["defect_type"] = "schottky_li_cl"
    atoms.info["n_pairs"] = int(n_pairs)
    return atoms


def _count_fixed_atoms(atoms: Atoms) -> int:
    """Count unique atom indices constrained by FixAtoms."""
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    return len(fixed)


def audit_structure(
    atoms: Atoms,
    name: str,
    min_distance_threshold: float = 1.5,
    is_slab: bool = False,
) -> StructureAudit:
    """Verify minimum interatomic distance, box widths, symmetry, and slab vacuum."""
    if len(atoms) < 2:
        raise ValueError(f"Structure {name!r} must contain at least 2 atoms for distance auditing.")

    dmat = atoms.get_all_distances(mic=True)
    np.fill_diagonal(dmat, np.inf)
    min_dist = float(np.min(dmat))
    if min_dist < float(min_distance_threshold):
        raise ValueError(
            f"Atomic overlap detected in {name!r}: min_distance={min_dist:.4f} A "
            f"< threshold={min_distance_threshold:.4f} A."
        )

    cell = atoms.cell.array
    vol = float(abs(np.linalg.det(cell)))
    if vol <= 1e-8:
        raise ValueError(f"Structure {name!r} has near-zero cell volume ({vol}).")

    face_areas = (
        float(np.linalg.norm(np.cross(cell[1], cell[2]))),
        float(np.linalg.norm(np.cross(cell[2], cell[0]))),
        float(np.linalg.norm(np.cross(cell[0], cell[1]))),
    )
    widths = [vol / area for area in face_areas]
    min_box_width_ang = float(min(widths))

    vacuum_gap_ang: float | None = None
    if is_slab:
        c_perp = vol / float(np.linalg.norm(np.cross(cell[0], cell[1])))
        z_span = float(atoms.positions[:, 2].max() - atoms.positions[:, 2].min())
        vacuum_gap_ang = float(c_perp - z_span)

    total_mass_amu = float(atoms.get_masses().sum())
    density = float(total_mass_amu * AMU_PER_ANG3_TO_G_CM3 / vol)

    pmg_struct = AseAtomsAdaptor.get_structure(atoms)
    try:
        sg_symbol, sg_number = pmg_struct.get_space_group_info(symprec=1e-2)
    except Exception:
        sg_symbol, sg_number = ("P1", 1)

    lengths = tuple(round(float(x), 6) for x in atoms.cell.lengths())
    angles = tuple(round(float(x), 6) for x in atoms.cell.angles())
    pbc = tuple(bool(x) for x in atoms.pbc)

    return StructureAudit(
        name=name,
        formula=pmg_struct.composition.formula,
        n_atoms=len(atoms),
        spacegroup_symbol=str(sg_symbol),
        spacegroup_number=int(sg_number),
        cell_lengths_ang=(lengths[0], lengths[1], lengths[2]),
        cell_angles_deg=(angles[0], angles[1], angles[2]),
        volume_ang3=round(vol, 6),
        density_g_cm3=round(density, 6),
        min_distance_ang=round(min_dist, 6),
        min_box_width_ang=round(min_box_width_ang, 6),
        pbc=(pbc[0], pbc[1], pbc[2]),
        vacuum_gap_ang=round(vacuum_gap_ang, 6) if vacuum_gap_ang is not None else None,
        n_fixed_atoms=_count_fixed_atoms(atoms),
        cif_path=None,
    )


def export_cif(atoms: Atoms, path: str | Path) -> Path:
    """Export an ASE Atoms object as explicit P1 CIF for reliable VESTA visualization."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    struct = AseAtomsAdaptor.get_structure(atoms)
    CifWriter(struct).write_file(str(out_path))
    return out_path


def build_stage3_structures(
    cfg: dict[str, Any],
    export_dir: str | Path | None = None,
) -> tuple[dict[str, Atoms], list[StructureAudit]]:
    """Build, audit, and export all Stage 3.1 crystal structures configured in YAML."""
    struct_cfg = cfg["structures"]
    out_dir = (
        resolve_project_path(export_dir)
        if export_dir is not None
        else resolve_project_path(struct_cfg.get("export_dir", "outputs/stage3/structures"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    min_dist_thresh = float(struct_cfg.get("min_interatomic_distance", 1.5))

    cu_cfg = struct_cfg["cu_bulk"]
    cu_bulk = build_bulk_supercell(
        element=str(cu_cfg.get("element", "Cu")),
        crystalstructure=str(cu_cfg.get("crystalstructure", "fcc")),
        a=float(cu_cfg.get("a", 3.615)),
        cubic=bool(cu_cfg.get("cubic", True)),
        supercell=tuple(int(x) for x in cu_cfg.get("supercell", [3, 3, 3])),
    )

    cu_vac, _, _ = make_vacancy_defect(cu_bulk)

    sub_cfg = struct_cfg["cu_substitutional"]
    dopant = str(sub_cfg.get("dopant", "Ni"))
    cu_sub, _, _ = make_substitutional_defect(cu_bulk, dopant=dopant)

    slab_cfg = struct_cfg["cu_111_slab"]
    cu_slab = build_fcc111_slab(
        element=str(slab_cfg.get("element", "Cu")),
        a=float(slab_cfg.get("a", 3.615)),
        size=tuple(int(x) for x in slab_cfg.get("size", [3, 3, 5])),
        total_vacuum=float(slab_cfg.get("total_vacuum", 15.0)),
        fix_bottom_layers=int(slab_cfg.get("fix_bottom_layers", 2)),
    )

    li_cfg = struct_cfg["li3ocl_bulk"]
    li3ocl_bulk = build_li3ocl_supercell(
        a=float(li_cfg.get("a", 3.91)),
        supercell=tuple(int(x) for x in li_cfg.get("supercell", [3, 3, 3])),
    )

    structures: dict[str, Atoms] = {
        "cu_bulk_3x3x3": cu_bulk,
        "cu_vacancy_3x3x3": cu_vac,
        f"cu_substitutional_{dopant.lower()}_3x3x3": cu_sub,
        "cu_111_slab": cu_slab,
        "li3ocl_bulk_3x3x3": li3ocl_bulk,
    }

    schottky_cfg = struct_cfg.get("li3ocl_schottky", {})
    if bool(schottky_cfg.get("enabled", True)):
        li3ocl_schottky = make_li3ocl_schottky_defect(
            li3ocl_bulk,
            n_pairs=int(schottky_cfg.get("n_pairs", 2)),
        )
        structures["li3ocl_schottky_3x3x3"] = li3ocl_schottky

    audits: list[StructureAudit] = []
    for name, atoms in structures.items():
        is_slab = atoms.info.get("structure_type") == "slab"
        audit = audit_structure(
            atoms,
            name=name,
            min_distance_threshold=min_dist_thresh,
            is_slab=is_slab,
        )
        cif_path = export_cif(atoms, out_dir / f"{name}.cif")
        audit.cif_path = str(cif_path)
        audits.append(audit)

    summary_path = out_dir / "structures_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump([a.to_dict() for a in audits], f, indent=2)

    return structures, audits

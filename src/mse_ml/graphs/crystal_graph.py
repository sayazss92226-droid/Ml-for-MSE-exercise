"""Periodic 3D crystal structure to PyTorch Geometric multigraph conversion."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pymatgen.core import Element, Structure
from torch_geometric.data import Data

_BLOCK_TO_IDX = {"s": 0, "p": 1, "d": 2, "f": 3}


def _safe_float(val: Any, default: float) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return default


def build_element_feature_table(max_z: int = 103) -> torch.Tensor:
    """Build a deterministic (max_z + 1, 11) float32 lookup table from periodic constants.

    All values come strictly from universal elemental properties (no dataset statistics),
    eliminating train/validation leakage while giving the GNN periodic-table inductive bias
    for unseen chemical systems under GroupKFold(chemsys).
    """
    feat_dim = 11
    table = torch.zeros((max_z + 1, feat_dim), dtype=torch.float32)
    for z in range(1, max_z + 1):
        el = Element.from_Z(z)
        group = _safe_float(el.group, 3.0) / 18.0
        row = _safe_float(el.row, 4.0) / 7.0
        electroneg = _safe_float(el.X, 1.8) / 4.0
        radius = (
            _safe_float(el.atomic_radius, 0.0)
            or _safe_float(el.atomic_radius_calculated, 0.0)
            or _safe_float(el.van_der_waals_radius, 1.5)
        ) / 2.6
        mass = math.log1p(_safe_float(el.atomic_mass, float(z) * 2.0)) / 5.7
        mendeleev = _safe_float(el.mendeleev_no, 50.0) / 103.0
        z_norm = float(z) / 100.0

        block_vec = [0.0, 0.0, 0.0, 0.0]
        b_idx = _BLOCK_TO_IDX.get(str(el.block), 0)
        block_vec[b_idx] = 1.0

        table[z] = torch.tensor(
            [group, row, electroneg, radius, mass, mendeleev, z_norm, *block_vec],
            dtype=torch.float32,
        )
    return table


_ELEMENT_FEATURE_TABLE = build_element_feature_table(max_z=103)


class GaussianDistanceExpansion:
    """Expand scalar interatomic distances into continuous Gaussian RBF edge vectors."""

    def __init__(
        self,
        dmin: float = 0.0,
        dmax: float = 5.0,
        num_rbf: int = 40,
        sigma: float | None = None,
        use_cutoff_envelope: bool = True,
    ) -> None:
        if num_rbf < 2:
            raise ValueError(f"num_rbf must be >= 2, got {num_rbf}")
        if dmax <= dmin:
            raise ValueError(f"dmax ({dmax}) must exceed dmin ({dmin})")
        self.dmin = float(dmin)
        self.dmax = float(dmax)
        self.num_rbf = int(num_rbf)
        self.centers = torch.linspace(self.dmin, self.dmax, self.num_rbf, dtype=torch.float32)
        step = float(self.centers[1] - self.centers[0])
        self.sigma = float(sigma) if sigma is not None else max(step, 1e-4)
        self.use_cutoff_envelope = bool(use_cutoff_envelope)

    def __call__(self, distances: torch.Tensor) -> torch.Tensor:
        """Map 1D distance tensor [E] -> RBF feature tensor [E, num_rbf]."""
        d = distances.to(dtype=torch.float32).view(-1, 1)
        diff = d - self.centers.to(device=d.device).view(1, -1)
        rbf = torch.exp(-(diff ** 2) / (self.sigma ** 2))
        if self.use_cutoff_envelope:
            # Smooth cosine envelope goes continuously to 0 at d >= dmax
            env = torch.where(
                d < self.dmax,
                0.5 * (torch.cos(math.pi * torch.clamp(d, min=0.0) / self.dmax) + 1.0),
                torch.zeros_like(d),
            )
            rbf = rbf * env
        return rbf


def _extract_site_atomic_number(site: Any) -> int:
    """Return dominant atomic number Z for ordered or partially disordered sites."""
    if hasattr(site, "specie") and site.is_ordered:
        return int(site.specie.Z)
    species_map = site.species
    dominant_sp = max(species_map.items(), key=lambda kv: float(kv[1]))[0]
    return int(dominant_sp.Z)


def structure_to_graph(
    structure_or_path: Structure | str | Path,
    target: float | None = None,
    cutoff: float = 5.0,
    max_neighbors: int | None = 12,
    num_rbf: int = 40,
    rbf_sigma: float | None = None,
    use_cutoff_envelope: bool = True,
    shell_tol: float = 1e-4,
    chemsys: str | None = None,
    reduced_formula: str | None = None,
) -> Data:
    """Convert a pymatgen Structure or CIF file into a periodic PyG multigraph Data object.

    Uses Periodic Boundary Conditions (PBC) via ``Structure.get_all_neighbors`` and keeps
    entire coordination shells across ``max_neighbors`` boundaries (within ``shell_tol``)
    so graph topology and edge distances remain invariant under supercell expansion,
    translation, rotation, and atom permutation.
    """
    if isinstance(structure_or_path, (str, Path)):
        structure = Structure.from_file(str(structure_or_path))
    else:
        structure = structure_or_path

    n_atoms = len(structure)
    if n_atoms == 0:
        raise ValueError("Cannot build crystal graph from empty Structure.")

    z_list = [_extract_site_atomic_number(site) for site in structure]
    z_tensor = torch.tensor(z_list, dtype=torch.long)
    z_clamped = torch.clamp(z_tensor, min=0, max=_ELEMENT_FEATURE_TABLE.shape[0] - 1)
    x_tensor = _ELEMENT_FEATURE_TABLE[z_clamped].clone()

    all_nbrs = structure.get_all_neighbors(r=float(cutoff))
    src_idx: list[int] = []
    dst_idx: list[int] = []
    dists: list[float] = []

    fallback_radii = [float(cutoff) * 1.5, float(cutoff) * 2.0, 12.0]
    max_edge_d = float(cutoff)

    for i, nbrs in enumerate(all_nbrs):
        if len(nbrs) == 0:
            for r_try in fallback_radii:
                nbrs = structure.get_neighbors(structure[i], r=r_try)
                if len(nbrs) > 0:
                    max_edge_d = max(max_edge_d, r_try)
                    break

        nbrs_sorted = sorted(nbrs, key=lambda n: float(n.nn_distance))
        if max_neighbors is not None and len(nbrs_sorted) > max_neighbors:
            d_cut = float(nbrs_sorted[max_neighbors - 1].nn_distance)
            nbrs_sorted = [n for n in nbrs_sorted if float(n.nn_distance) <= d_cut + shell_tol]

        for nbr in nbrs_sorted:
            src_idx.append(int(nbr.index))
            dst_idx.append(i)
            dists.append(float(nbr.nn_distance))

    if len(dists) == 0:
        # Degenerate single-atom vacuum box safeguard
        src_idx = list(range(n_atoms))
        dst_idx = list(range(n_atoms))
        dists = [0.0] * n_atoms

    edge_index = torch.tensor([src_idx, dst_idx], dtype=torch.long)
    edge_dist_1d = torch.tensor(dists, dtype=torch.float32)

    rbf = GaussianDistanceExpansion(
        dmin=0.0,
        dmax=max_edge_d,
        num_rbf=num_rbf,
        sigma=rbf_sigma,
        use_cutoff_envelope=use_cutoff_envelope,
    )
    edge_attr = rbf(edge_dist_1d)

    pos = torch.tensor(np.asarray(structure.cart_coords, dtype=np.float32), dtype=torch.float32)
    cell = torch.tensor(np.asarray(structure.lattice.matrix, dtype=np.float32), dtype=torch.float32).unsqueeze(0)

    data_kwargs: dict[str, Any] = {
        "x": x_tensor,
        "z": z_tensor,
        "pos": pos,
        "cell": cell,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_dist": edge_dist_1d.view(-1, 1),
        "chemsys": chemsys or structure.composition.chemical_system,
        "reduced_formula": reduced_formula or structure.composition.reduced_formula,
    }
    if target is not None:
        data_kwargs["y"] = torch.tensor([float(target)], dtype=torch.float32)

    return Data(**data_kwargs)

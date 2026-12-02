"""PyTorch Geometric InMemoryDataset for periodic 3D crystal multigraphs."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pymatgen.core import Structure
from torch_geometric.data import Data, InMemoryDataset

from mse_ml.graphs.crystal_graph import structure_to_graph


class CrystalGraphDataset(InMemoryDataset):
    """Cached PyG InMemoryDataset converting Structures/CIFs into periodic multigraphs."""

    def __init__(
        self,
        root: str | Path,
        structures: Sequence[Structure | str | Path] | None = None,
        targets: Sequence[float] | None = None,
        chemsys_list: Sequence[str] | None = None,
        reduced_formulas: Sequence[str] | None = None,
        cache_name: str = "crystal_graphs",
        cutoff: float = 5.0,
        max_neighbors: int | None = 12,
        num_rbf: int = 40,
        rbf_sigma: float | None = None,
        use_cutoff_envelope: bool = True,
        shell_tol: float = 1e-4,
        transform=None,
        pre_transform=None,
    ) -> None:
        self._structures = list(structures) if structures is not None else []
        self._targets = list(targets) if targets is not None else None
        self._chemsys_list = list(chemsys_list) if chemsys_list is not None else None
        self._reduced_formulas = list(reduced_formulas) if reduced_formulas is not None else None

        if self._targets is not None and len(self._targets) != len(self._structures):
            raise ValueError("targets length must match structures length.")

        self.cutoff = float(cutoff)
        self.max_neighbors = max_neighbors
        self.num_rbf = int(num_rbf)
        self.rbf_sigma = rbf_sigma
        self.use_cutoff_envelope = bool(use_cutoff_envelope)
        self.shell_tol = float(shell_tol)

        env_flag = "env1" if self.use_cutoff_envelope else "env0"
        max_nb_tag = "all" if self.max_neighbors is None else str(self.max_neighbors)
        n_tag = len(self._structures)
        self._processed_filename = (
            f"{cache_name}_n{n_tag}_rc{self.cutoff:.2f}_nb{max_nb_tag}_rbf{self.num_rbf}_{env_flag}.pt"
        )

        super().__init__(str(root), transform=transform, pre_transform=pre_transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return []

    @property
    def processed_file_names(self) -> list[str]:
        return [self._processed_filename]

    def download(self) -> None:
        pass

    def process(self) -> None:
        if not self._structures:
            raise ValueError(
                f"Processed cache '{self.processed_paths[0]}' not found and no structures were provided."
            )

        data_list: list[Data] = []
        total = len(self._structures)
        print(
            f"[Graph] Building {total} periodic crystal graphs "
            f"(cutoff={self.cutoff} A, max_neighbors={self.max_neighbors}, num_rbf={self.num_rbf})...",
            flush=True,
        )
        for idx, struct in enumerate(self._structures):
            y_val = float(self._targets[idx]) if self._targets is not None else None
            cs = self._chemsys_list[idx] if self._chemsys_list is not None else None
            rf = self._reduced_formulas[idx] if self._reduced_formulas is not None else None
            g = structure_to_graph(
                struct,
                target=y_val,
                cutoff=self.cutoff,
                max_neighbors=self.max_neighbors,
                num_rbf=self.num_rbf,
                rbf_sigma=self.rbf_sigma,
                use_cutoff_envelope=self.use_cutoff_envelope,
                shell_tol=self.shell_tol,
                chemsys=cs,
                reduced_formula=rf,
            )
            if self.pre_transform is not None:
                g = self.pre_transform(g)
            data_list.append(g)

            if (idx + 1) % 2000 == 0 or (idx + 1) == total:
                print(f"[Graph]   Constructed {idx + 1}/{total} crystal graphs", flush=True)

        self.save(data_list, self.processed_paths[0])
        print(f"[Graph] Saved PyG dataset cache to {self.processed_paths[0]}", flush=True)

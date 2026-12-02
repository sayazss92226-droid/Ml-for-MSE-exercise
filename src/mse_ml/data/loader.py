"""Standardized crystal/composition dataset loaders with polymorph deduplication."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Lattice, Structure

from mse_ml.config import resolve_project_path


def _canonicalize_record(item: Any) -> tuple[Composition | None, Any]:
    """Extract a pymatgen Composition and optional Structure from a raw field."""
    if item is None or (isinstance(item, float) and np.isnan(item)):
        return None, None
    if hasattr(item, "composition"):
        return item.composition, item
    if isinstance(item, Composition):
        return item, None
    try:
        return Composition(str(item)), None
    except Exception:
        return None, None


def _standardize_dataframe(
    df: pd.DataFrame,
    struct_or_comp_col: str,
    target_col: str,
    deduplicate_polymorphs: bool = True,
    keep_lowest_target: bool = True,
    max_samples: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Normalize schema to formula, composition, reduced_formula, chemsys, target, [structure]."""
    work = df.copy()
    work["target"] = pd.to_numeric(work[target_col], errors="coerce")
    work = work.dropna(subset=["target", struct_or_comp_col]).reset_index(drop=True)

    comps: list[Composition | None] = []
    structs: list[Any] = []
    for val in work[struct_or_comp_col]:
        comp, struct = _canonicalize_record(val)
        comps.append(comp)
        structs.append(struct)

    work["composition"] = comps
    work["structure"] = structs
    work = work.dropna(subset=["composition"]).reset_index(drop=True)

    work["formula"] = work["composition"].apply(lambda c: c.formula)
    work["reduced_formula"] = work["composition"].apply(lambda c: c.reduced_formula)
    work["chemsys"] = work["composition"].apply(lambda c: c.chemical_system)

    if deduplicate_polymorphs:
        before = len(work)
        work = work.sort_values("target", ascending=keep_lowest_target)
        work = work.drop_duplicates(subset=["reduced_formula"], keep="first").reset_index(drop=True)
        print(f"[Data] Deduplicated polymorphs by reduced_formula: {before} -> {len(work)}", flush=True)

    if max_samples is not None and len(work) > max_samples:
        work = work.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        print(f"[Data] Subsampled deterministically (seed={seed}): {len(work)} rows", flush=True)

    keep_cols = ["formula", "composition", "reduced_formula", "chemsys", "target"]
    if work["structure"].notna().any():
        keep_cols.append("structure")
    return work[keep_cols].reset_index(drop=True)


def load_matminer_dataset(
    dataset_name: str = "matbench_perovskites",
    target_col: str | None = None,
    deduplicate_polymorphs: bool = True,
    max_samples: int | None = None,
    seed: int = 42,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load and standardize a matminer dataset (supports both structure and formula tables)."""
    if cache_path is not None and Path(cache_path).exists():
        print(f"[Data] Loading cached dataset from {cache_path}", flush=True)
        cached = pd.read_pickle(cache_path)
        if max_samples is not None and len(cached) > max_samples:
            cached = cached.sample(n=max_samples, random_state=seed).reset_index(drop=True)
            print(f"[Data] Subsampled deterministically (seed={seed}): {len(cached)} rows", flush=True)
        return cached

    from matminer.datasets import load_dataset

    print(f"[Data] Loading matminer dataset '{dataset_name}'...", flush=True)
    raw = load_dataset(dataset_name)

    candidate_struct_cols = ["structure", "composition", "formula", "pretty_formula"]
    struct_col = next((c for c in candidate_struct_cols if c in raw.columns), None)
    if struct_col is None:
        raise ValueError(f"Could not find structure/formula column in {list(raw.columns)}")

    if target_col is None or target_col not in raw.columns:
        non_input_cols = [c for c in raw.columns if c not in candidate_struct_cols]
        if not non_input_cols:
            raise ValueError(f"Could not infer target column from {list(raw.columns)}")
        target_col = non_input_cols[-1]
        print(f"[Data] Inferred target_col='{target_col}'", flush=True)

    # Standardize and cache the full dataset before applying max_samples
    # so a small smoke run never truncates the reusable pickle cache.
    df = _standardize_dataframe(
        raw,
        struct_or_comp_col=struct_col,
        target_col=target_col,
        deduplicate_polymorphs=deduplicate_polymorphs,
        max_samples=None,
        seed=seed,
    )

    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(out)
        print(f"[Data] Cached standardized dataset to {out}", flush=True)

    if max_samples is not None and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        print(f"[Data] Subsampled deterministically (seed={seed}): {len(df)} rows", flush=True)

    return df


def load_mp_api_dataset(
    elements_include: list[str] | None = None,
    num_elements: tuple[int, int] = (2, 3),
    max_e_hull: float = 0.1,
    target_field: str = "formation_energy_per_atom",
    deduplicate_polymorphs: bool = True,
    max_samples: int | None = 1500,
    seed: int = 42,
    cache_path: str | Path | None = None,
) -> pd.DataFrame:
    """Query Materials Project summary docs via MP_API_KEY and standardize output."""
    if cache_path is not None and Path(cache_path).exists():
        print(f"[Data] Loading cached MP dataset from {cache_path}")
        cached = pd.read_pickle(cache_path)
        if max_samples is not None and len(cached) > max_samples:
            cached = cached.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        return cached

    api_key = os.environ.get("MP_API_KEY")
    if not api_key:
        raise RuntimeError(
            "MP_API_KEY environment variable is not set. "
            "Export MP_API_KEY or switch data.source to 'matminer' / 'synthetic'."
        )

    from mp_api.client import MPRester

    fields = ["material_id", "formula_pretty", "structure", target_field]
    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(
            elements=elements_include,
            num_elements=tuple(num_elements),
            energy_above_hull=(0.0, max_e_hull),
            fields=fields,
        )

    rows = [
        {"structure": d.structure, target_field: getattr(d, target_field)}
        for d in docs
        if getattr(d, target_field, None) is not None and d.structure is not None
    ]
    raw = pd.DataFrame(rows)
    df = _standardize_dataframe(
        raw,
        struct_or_comp_col="structure",
        target_col=target_field,
        deduplicate_polymorphs=deduplicate_polymorphs,
        max_samples=max_samples,
        seed=seed,
    )

    if cache_path is not None:
        out = Path(cache_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(out)

    return df


def generate_synthetic_materials_dataset(n_samples: int = 240, seed: int = 42) -> pd.DataFrame:
    """Build an offline synthetic alloy/oxide dataset with strong chemsys-level clustering.

    Closely related stoichiometries within the same chemical system share a latent baseline
    plus smooth compositional variation, intentionally reproducing the real-world mechanism
    where naive random KFold leaks family identity across train/validation splits.
    """
    rng = np.random.default_rng(seed)
    a_elems = ["Li", "Na", "K", "Mg", "Ca", "Sr", "Ba"]
    b_elems = ["Ti", "Zr", "Fe", "Co", "Ni", "Mn", "Nb", "Al"]
    c_elems = ["O", "S", "F", "N"]

    records: list[dict[str, Any]] = []
    families: list[tuple[str, str, str, float]] = []
    for a in a_elems:
        for b in b_elems:
            for c in c_elems[:2]:
                families.append((a, b, c, float(rng.uniform(-3.8, -0.4))))

    rng.shuffle(families)
    n_families = max(12, min(len(families), n_samples // 6))
    selected_families = families[:n_families]

    seen_formulas: set[str] = set()
    idx = 0
    while len(records) < n_samples:
        a, b, c, base_e = selected_families[idx % n_families]
        idx += 1
        x_a = int(rng.integers(1, 5))
        x_b = int(rng.integers(1, 4))
        x_c = int(rng.integers(2, 8))
        raw_formula = f"{a}{x_a}{b}{x_b}{c}{x_c}"
        comp = Composition(raw_formula)
        if comp.reduced_formula in seen_formulas:
            continue
        seen_formulas.add(comp.reduced_formula)

        frac_a = comp.get_atomic_fraction(a)
        frac_b = comp.get_atomic_fraction(b)
        target = (
            base_e
            + 1.6 * (frac_a - 0.22) ** 2
            - 0.7 * frac_b
            + 0.25 * np.sin(4.0 * frac_a)
            + float(rng.normal(0.0, 0.03))
        )
        records.append(
            {
                "formula": comp.formula,
                "composition": comp,
                "reduced_formula": comp.reduced_formula,
                "chemsys": comp.chemical_system,
                "target": float(target),
            }
        )

    return pd.DataFrame(records)


def generate_synthetic_crystal_dataset(n_samples: int = 80, seed: int = 42) -> pd.DataFrame:
    """Build an offline synthetic 3D crystal Structure dataset with chemsys grouping.

    Generates rocksalt, CsCl, zincblende, and cubic perovskite pymatgen Structures across
    distinct chemical systems with lattice-parameter and packing variations, assigning a
    smooth structure-dependent bulk-modulus-like target (log10 proxy) so 3D GNNs and
    compositional baselines can be verified offline without network access.
    """
    rng = np.random.default_rng(seed)
    cations = ["Li", "Na", "Mg", "Ca", "Al", "Ti", "Fe", "Zn", "Zr"]
    anions = ["O", "S", "N", "F", "Cl"]
    b_sites = ["Ti", "Zr", "Fe", "Al", "Nb"]

    prototypes = ["rocksalt", "cscl", "zincblende", "perovskite"]
    records: list[dict[str, Any]] = []

    binary_pairs = [(c, a) for c in cations for a in anions]
    ternary_triples = [(c, b, a) for c in cations[:5] for b in b_sites for a in anions[:3] if c != b]
    rng.shuffle(binary_pairs)
    rng.shuffle(ternary_triples)

    for idx in range(n_samples):
        proto = prototypes[idx % len(prototypes)]
        strain = float(rng.uniform(0.92, 1.12))
        if proto == "perovskite":
            a_el, b_el, x_el = ternary_triples[(idx // len(prototypes)) % len(ternary_triples)]
            a_lat = float(rng.uniform(3.75, 4.35)) * strain
            struct = Structure(
                Lattice.cubic(a_lat),
                [a_el, b_el, x_el, x_el, x_el],
                [
                    [0.0, 0.0, 0.0],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.5, 0.0],
                    [0.5, 0.0, 0.5],
                    [0.0, 0.5, 0.5],
                ],
            )
        elif proto == "rocksalt":
            c_el, a_el = binary_pairs[(idx // len(prototypes)) % len(binary_pairs)]
            a_lat = float(rng.uniform(4.1, 5.4)) * strain
            struct = Structure(
                Lattice.cubic(a_lat),
                [c_el, c_el, c_el, c_el, a_el, a_el, a_el, a_el],
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.5],
                    [0.5, 0.0, 0.5],
                    [0.5, 0.5, 0.0],
                    [0.5, 0.5, 0.5],
                    [0.5, 0.0, 0.0],
                    [0.0, 0.5, 0.0],
                    [0.0, 0.0, 0.5],
                ],
            )
        elif proto == "cscl":
            c_el, a_el = binary_pairs[(idx // len(prototypes)) % len(binary_pairs)]
            a_lat = float(rng.uniform(2.8, 3.8)) * strain
            struct = Structure(
                Lattice.cubic(a_lat),
                [c_el, a_el],
                [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            )
        else:  # zincblende
            c_el, a_el = binary_pairs[(idx // len(prototypes)) % len(binary_pairs)]
            a_lat = float(rng.uniform(4.3, 5.8)) * strain
            struct = Structure(
                Lattice.cubic(a_lat),
                [c_el, a_el, c_el, a_el],
                [
                    [0.0, 0.0, 0.0],
                    [0.25, 0.25, 0.25],
                    [0.0, 0.5, 0.5],
                    [0.25, 0.75, 0.75],
                ],
            )

        # Physically motivated bulk modulus log10 proxy: stiffer when volume/atom & bond length are smaller
        vol_per_atom = struct.volume / len(struct)
        mean_x = float(np.mean([float(sp.X or 1.8) for sp in struct.species]))
        target = float(
            2.95
            - 0.045 * vol_per_atom
            + 0.18 * (mean_x - 2.0)
            + float(rng.normal(0.0, 0.03))
        )
        comp = struct.composition
        records.append(
            {
                "formula": comp.formula,
                "composition": comp,
                "reduced_formula": comp.reduced_formula,
                "chemsys": comp.chemical_system,
                "target": target,
                "structure": struct,
            }
        )

    return pd.DataFrame(records)


def load_dataset_from_config(cfg: dict[str, Any], source_override: str | None = None) -> pd.DataFrame:
    """Dispatch dataset loading based on YAML config and optional CLI override."""
    data_cfg = cfg["data"]
    source = source_override or data_cfg["source"]
    seed = int(cfg.get("seed", 42))
    max_samples = data_cfg.get("max_samples")

    raw_cache = data_cfg.get("cache_path")
    resolved_cache: Path | None = None
    if raw_cache:
        tag = data_cfg["dataset_name"] if source == "matminer" else source
        resolved_cache = resolve_project_path(str(raw_cache).format(dataset_name=tag))

    if source == "synthetic":
        n = int(max_samples) if max_samples is not None else 240
        return generate_synthetic_materials_dataset(n_samples=n, seed=seed)
    if source == "synthetic_crystal":
        n = int(max_samples) if max_samples is not None else 80
        return generate_synthetic_crystal_dataset(n_samples=n, seed=seed)
    if source == "matminer":
        return load_matminer_dataset(
            dataset_name=data_cfg["dataset_name"],
            target_col=data_cfg.get("target_col"),
            deduplicate_polymorphs=bool(data_cfg.get("deduplicate_polymorphs", True)),
            max_samples=max_samples,
            seed=seed,
            cache_path=resolved_cache,
        )
    if source == "mp_api":
        mp_cfg = data_cfg.get("mp_api", {})
        return load_mp_api_dataset(
            elements_include=mp_cfg.get("elements_include"),
            num_elements=tuple(mp_cfg.get("num_elements", (2, 3))),
            max_e_hull=float(mp_cfg.get("max_e_hull", 0.1)),
            target_field=mp_cfg.get("target_field", "formation_energy_per_atom"),
            deduplicate_polymorphs=bool(data_cfg.get("deduplicate_polymorphs", True)),
            max_samples=max_samples,
            seed=seed,
            cache_path=resolved_cache,
        )
    raise ValueError(f"Unsupported data source: '{source}'")

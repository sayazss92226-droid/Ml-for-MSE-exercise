"""Offline pytest suite for Stage 2: periodic crystal graph invariance & manual PyTorch GNN loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from pymatgen.core import Lattice, Structure
from scipy.spatial.transform import Rotation

from mse_ml.data import generate_synthetic_crystal_dataset
from mse_ml.features import featurize_compositions
from mse_ml.graphs import CrystalGraphDataset, structure_to_graph
from mse_ml.models import CrystalGraphConvNet
from mse_ml.training import run_stage2_benchmark
from mse_ml.utils import plot_stage2_comparison, plot_stage2_training_curves


def _make_distorted_bto() -> Structure:
    """Distorted ternary perovskite BaTiO3 so local geometry is non-centrosymmetric."""
    lattice = Lattice.orthorhombic(3.98, 4.02, 4.09)
    return Structure(
        lattice,
        ["Ba", "Ti", "O", "O", "O"],
        [
            [0.01, 0.02, 0.00],
            [0.52, 0.48, 0.55],
            [0.50, 0.51, 0.02],
            [0.49, 0.01, 0.52],
            [0.02, 0.50, 0.49],
        ],
    )


def _rigid_rotate_structure(struct: Structure, rot_matrix: np.ndarray) -> Structure:
    new_lattice = Lattice(struct.lattice.matrix @ rot_matrix.T)
    new_cart = struct.cart_coords @ rot_matrix.T
    return Structure(
        new_lattice,
        struct.species,
        new_cart,
        coords_are_cartesian=True,
    )


def test_crystal_graph_supercell_translation_rotation_permutation_invariance(tmp_path: Path) -> None:
    orig = _make_distorted_bto()
    cif_path = tmp_path / "distorted_bto.cif"
    orig.to(filename=str(cif_path))

    # 1. Load directly from CIF and from Structure
    g_orig = structure_to_graph(orig, target=2.15, cutoff=5.0, max_neighbors=12, num_rbf=40)
    g_cif = structure_to_graph(cif_path, target=2.15, cutoff=5.0, max_neighbors=12, num_rbf=40)
    assert torch.allclose(g_orig.x, g_cif.x, atol=1e-5)
    assert torch.allclose(g_orig.edge_dist.sort(dim=0).values, g_cif.edge_dist.sort(dim=0).values, atol=1e-4)

    # 2. Periodic translation (cart shift wrapped into unit cell)
    translated = orig.copy()
    translated.translate_sites(
        indices=list(range(len(translated))),
        vector=[1.37, -2.41, 0.89],
        frac_coords=False,
        to_unit_cell=True,
    )
    g_trans = structure_to_graph(translated, cutoff=5.0, max_neighbors=12, num_rbf=40)

    # 3. Rigid 37-degree 3D rotation around [1, 2, 3]
    axis = np.array([1.0, 2.0, 3.0])
    axis = axis / np.linalg.norm(axis)
    rot_mat = Rotation.from_rotvec(np.deg2rad(37.0) * axis).as_matrix()
    rotated = _rigid_rotate_structure(orig, rot_mat)
    g_rot = structure_to_graph(rotated, cutoff=5.0, max_neighbors=12, num_rbf=40)

    # 4. 2x2x2 supercell expansion (8x atoms & edges, invariant mean node/edge distributions)
    supercell = orig.copy()
    supercell.make_supercell([2, 2, 2])
    g_super = structure_to_graph(supercell, cutoff=5.0, max_neighbors=12, num_rbf=40)

    # 5. Random atom index permutation
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(orig))
    permuted = Structure(
        orig.lattice,
        [orig.species[i] for i in perm],
        [orig.frac_coords[i] for i in perm],
    )
    g_perm = structure_to_graph(permuted, cutoff=5.0, max_neighbors=12, num_rbf=40)

    # Verify mean node features and edge distance distributions match
    orig_dist_sorted = g_orig.edge_dist.view(-1).sort().values
    for name, g_t in [("translation", g_trans), ("rotation_37deg", g_rot), ("permutation", g_perm)]:
        assert torch.allclose(g_t.x.mean(dim=0), g_orig.x.mean(dim=0), atol=1e-5), f"{name} node mean mismatch"
        assert g_t.edge_dist.numel() == g_orig.edge_dist.numel(), f"{name} edge count mismatch"
        assert torch.allclose(
            g_t.edge_dist.view(-1).sort().values, orig_dist_sorted, atol=1e-5
        ), f"{name} edge distance mismatch"
        assert torch.allclose(
            g_t.edge_attr.mean(dim=0), g_orig.edge_attr.mean(dim=0), atol=1e-5
        ), f"{name} RBF mean mismatch"

    assert len(g_super.x) == 8 * len(g_orig.x)
    assert g_super.edge_dist.numel() == 8 * g_orig.edge_dist.numel()
    assert torch.allclose(g_super.x.mean(dim=0), g_orig.x.mean(dim=0), atol=1e-5)
    super_dist_sorted = g_super.edge_dist.view(-1).sort().values
    assert torch.allclose(super_dist_sorted[::8], orig_dist_sorted, atol=1e-5)
    assert torch.allclose(g_super.edge_attr.mean(dim=0), g_orig.edge_attr.mean(dim=0), atol=1e-5)

    # Verify end-to-end CGCNN prediction invariance in eval() mode
    torch.manual_seed(0)
    model = CrystalGraphConvNet(
        node_in_dim=g_orig.x.size(-1),
        edge_in_dim=g_orig.edge_attr.size(-1),
        hidden_dim=64,
        edge_dim=32,
        n_conv=3,
        dropout=0.1,
    )
    model.eval()
    with torch.no_grad():
        pred_orig = model(g_orig)
        for name, g_t in [
            ("translation", g_trans),
            ("rotation_37deg", g_rot),
            ("supercell_2x2x2", g_super),
            ("permutation", g_perm),
        ]:
            pred_t = model(g_t)
            assert torch.allclose(pred_t, pred_orig, atol=1e-4), (
                f"Model prediction not invariant under {name}: {pred_t.item()} vs {pred_orig.item()}"
            )


def test_crystal_graph_dataset_caching_and_isolated_atom_fallback(tmp_path: Path) -> None:
    wide_box = Structure(
        Lattice.cubic(14.0),
        ["Si", "Ge"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    bto = _make_distorted_bto()

    ds1 = CrystalGraphDataset(
        root=tmp_path / "graphs",
        structures=[bto, wide_box],
        targets=[2.1, 1.4],
        cache_name="unit_test",
        cutoff=3.0,
        max_neighbors=12,
        num_rbf=20,
    )
    assert len(ds1) == 2
    assert ds1[1].edge_index.size(1) > 0  # Fallback radius prevented isolated-atom empty graph
    assert torch.isfinite(ds1[1].edge_attr).all()

    # Reload strictly from disk cache without passing structures
    ds2 = CrystalGraphDataset(
        root=tmp_path / "graphs",
        structures=[bto, wide_box],
        targets=[2.1, 1.4],
        cache_name="unit_test",
        cutoff=3.0,
        max_neighbors=12,
        num_rbf=20,
    )
    assert len(ds2) == 2
    assert torch.allclose(ds1[0].edge_attr, ds2[0].edge_attr)


def test_stage2_manual_training_loop_checkpoint_tensorboard_and_group_cv(tmp_path: Path) -> None:
    df = generate_synthetic_crystal_dataset(n_samples=60, seed=17)
    X_df, valid_mask = featurize_compositions(df, preset="magpie", n_jobs=1)
    df = df.loc[valid_mask].reset_index(drop=True)

    graph_ds = CrystalGraphDataset(
        root=tmp_path / "processed",
        structures=df["structure"].tolist(),
        targets=df["target"].tolist(),
        chemsys_list=df["chemsys"].tolist(),
        reduced_formulas=df["reduced_formula"].tolist(),
        cache_name="synth_crystal",
        cutoff=5.0,
        max_neighbors=12,
        num_rbf=24,
    )

    out_dir = tmp_path / "out"
    report = run_stage2_benchmark(
        df=df,
        X_df=X_df,
        graph_dataset=graph_ds,
        output_dir=out_dir,
        device=torch.device("cpu"),
        n_splits=3,
        group_col="chemsys",
        xgb_params={"n_estimators": 30, "max_depth": 4, "n_jobs": 2},
        mlp_cfg={"epochs": 6, "batch_size": 16, "hidden_dim": 64, "n_blocks": 2, "patience": 4, "log_every": 0},
        gnn_cfg={"epochs": 6, "batch_size": 16, "hidden_dim": 48, "edge_dim": 24, "n_conv": 2, "patience": 4, "log_every": 0},
        run_mlp=True,
        seed=17,
    )

    assert set(report.models.keys()) == {
        "mean_baseline",
        "xgboost_magpie",
        "pytorch_mlp_magpie",
        "crystal_gnn_3d",
    }
    for res in report.models.values():
        assert np.isfinite(res.oof_mae)
        assert np.isfinite(res.oof_rmse)
        assert np.isfinite(res.oof_r2)

    # Checkpoints saved and loadable
    gnn_ckpts = list((out_dir / "checkpoints").glob("gnn_fold_*_best.pt"))
    mlp_ckpts = list((out_dir / "checkpoints").glob("mlp_fold_*_best.pt"))
    assert len(gnn_ckpts) == 3
    assert len(mlp_ckpts) == 3
    loaded_ckpt = torch.load(gnn_ckpts[0], map_location="cpu", weights_only=False)
    assert "model_state_dict" in loaded_ckpt and "target_mean" in loaded_ckpt

    # TensorBoard event files created
    tb_events = list((out_dir / "tb_logs").rglob("events.out.tfevents.*"))
    assert len(tb_events) >= 6

    # Plot generation succeeds
    comp_png = plot_stage2_comparison(report, out_dir / "comparison.png")
    curve_png = plot_stage2_training_curves(report, out_dir / "curves.png")
    assert comp_png.exists() and comp_png.stat().st_size > 0
    assert curve_png.exists() and curve_png.stat().st_size > 0

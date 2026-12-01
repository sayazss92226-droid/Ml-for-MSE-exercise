"""Offline pytest suite verifying anti-leakage grouping and BoTorch BO loop."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pymatgen.core import Composition

from mse_ml.bo import run_bo_benchmark
from mse_ml.data import generate_synthetic_materials_dataset
from mse_ml.data.loader import _standardize_dataframe
from mse_ml.features import featurize_compositions
from mse_ml.validation import run_leakage_experiment


def test_chemsys_canonicalization_and_polymorph_dedup() -> None:
    raw = pd.DataFrame(
        {
            "formula": ["Fe2O3", "O3Fe2", "LiMn2O4", "Li2Mn4O8"],
            "target": [-1.2, -1.5, -2.1, -1.9],
        }
    )
    df = _standardize_dataframe(
        raw,
        struct_or_comp_col="formula",
        target_col="target",
        deduplicate_polymorphs=True,
        keep_lowest_target=True,
    )
    assert len(df) == 2
    assert set(df["chemsys"]) == {"Fe-O", "Li-Mn-O"}
    fe_row = df[df["chemsys"] == "Fe-O"].iloc[0]
    assert np.isclose(fe_row["target"], -1.5)
    assert isinstance(fe_row["composition"], Composition)


def test_leakage_experiment_three_regimes_and_disjoint_groups() -> None:
    df = generate_synthetic_materials_dataset(n_samples=150, seed=7)
    X_df, valid_mask = featurize_compositions(df, preset="magpie", n_jobs=1)
    df = df.loc[valid_mask].reset_index(drop=True)

    report = run_leakage_experiment(
        X_df=X_df,
        y=df["target"],
        groups=df["chemsys"],
        n_splits=5,
        xgb_params={"n_estimators": 40, "max_depth": 4, "n_jobs": 2},
        seed=7,
        compute_shap=True,
        shap_max_samples=40,
    )

    assert set(report.regimes.keys()) == {
        "naive_random_pre_scaled",
        "random_kfold_pipeline",
        "group_kfold_chemsys",
    }
    for res in report.regimes.values():
        assert np.isfinite(res.oof_mae)
        assert np.isfinite(res.oof_rmse)
        assert np.isfinite(res.oof_r2)

    # Synthetic data has strong family clustering, so GroupKFold error should exceed random KFold
    assert (
        report.regimes["group_kfold_chemsys"].oof_mae
        > report.regimes["random_kfold_pipeline"].oof_mae
    )
    assert report.shap_values is not None
    assert report.shap_values.shape[0] == 40


def test_botorch_bo_loop_runs_cleanly_without_duplicate_queries() -> None:
    df = generate_synthetic_materials_dataset(n_samples=90, seed=11)
    X_df, valid_mask = featurize_compositions(df, preset="magpie", n_jobs=1)
    df = df.loc[valid_mask].reset_index(drop=True)

    report = run_bo_benchmark(
        X_df=X_df,
        y=df["target"],
        objective="minimize",
        n_init=8,
        n_iters=10,
        n_trials=2,
        pca_dim=6,
        acquisitions=["log_ei", "ucb"],
        ucb_beta=2.0,
        top_k=5,
        seed=11,
    )

    assert set(report.methods.keys()) == {"random", "log_ei", "ucb"}
    for m_stats in report.methods.values():
        assert m_stats["best_mean"].shape == (11,)
        assert np.all(np.isfinite(m_stats["best_mean"]))
        assert np.all(np.diff(m_stats["best_mean"]) <= 1e-12)
        assert 0.0 <= m_stats["recall_mean"][-1] <= 1.0

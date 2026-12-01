"""Matminer descriptor extraction keeping all scaling/imputation fold-local."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matminer.featurizers.composition import ElementProperty


def featurize_compositions(
    df: pd.DataFrame,
    preset: str = "magpie",
    n_jobs: int = 1,
    drop_zero_variance: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract numeric compositional descriptors without global scaling or imputation.

    Returns:
        (X_df, valid_mask): numeric feature DataFrame aligned to valid rows, plus boolean mask.
    """
    featurizer = ElementProperty.from_preset(preset)
    featurizer.set_n_jobs(n_jobs)

    feat_df = featurizer.featurize_dataframe(
        df[["composition"]].copy(),
        col_id="composition",
        ignore_errors=True,
        pbar=False,
    )
    feature_cols = featurizer.feature_labels()
    X = feat_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    valid_mask = ~X.isna().all(axis=1)
    X = X.loc[valid_mask].reset_index(drop=True)

    # Drop columns that are completely NaN across all valid rows
    X = X.dropna(axis=1, how="all")
    if drop_zero_variance:
        stds = X.std(axis=0, skipna=True)
        keep_cols = stds[stds > 1e-12].index.tolist()
        X = X[keep_cols]

    return X, valid_mask

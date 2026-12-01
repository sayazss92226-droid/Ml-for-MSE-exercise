"""Three-regime anti-data-leakage verification pipeline for materials datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression

@dataclass
class RegimeResult:
    """Metrics and out-of-fold predictions for one validation regime."""

    name: str
    description: str
    oof_mae: float
    oof_rmse: float
    oof_r2: float
    fold_maes: list[float]
    fold_rmses: list[float]
    oof_pred: np.ndarray

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("oof_pred", None)
        d["fold_mae_mean"] = float(np.mean(self.fold_maes))
        d["fold_mae_std"] = float(np.std(self.fold_maes))
        return d


@dataclass
class LeakageReport:
    """Complete output of the 3-regime anti-leakage comparison + SHAP values."""

    regimes: dict[str, RegimeResult]
    y_true: np.ndarray
    leakage_inflation_pct: float
    shap_values: np.ndarray | None
    shap_features: pd.DataFrame | None
    feature_names: list[str]

    def summary_table(self) -> pd.DataFrame:
        rows = []
        for res in self.regimes.values():
            rows.append(
                {
                    "regime": res.name,
                    "description": res.description,
                    "oof_mae": res.oof_mae,
                    "oof_rmse": res.oof_rmse,
                    "oof_r2": res.oof_r2,
                    "fold_mae_std": float(np.std(res.fold_maes)),
                }
            )
        return pd.DataFrame(rows)


def _make_xgb(xgb_params: dict[str, Any] | None, seed: int) -> XGBRegressor:
    params = dict(xgb_params or {})
    params.setdefault("n_estimators", 300)
    params.setdefault("learning_rate", 0.05)
    params.setdefault("max_depth", 6)
    params.setdefault("subsample", 0.8)
    params.setdefault("colsample_bytree", 0.8)
    params.setdefault("n_jobs", 4)
    params["random_state"] = seed
    params["objective"] = "reg:squarederror"
    return XGBRegressor(**params)


def _make_fold_pipeline(xgb_params: dict[str, Any] | None, seed: int) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_thresh", VarianceThreshold(threshold=1e-12)),
            ("scaler", StandardScaler()),
            ("model", _make_xgb(xgb_params, seed)),
        ]
    )


def _evaluate_splits(
    name: str,
    description: str,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    use_pipeline: bool,
    xgb_params: dict[str, Any] | None,
    seed: int,
    groups: np.ndarray | None = None,
    assert_disjoint_groups: bool = False,
) -> RegimeResult:
    oof_pred = np.empty_like(y, dtype=float)
    fold_maes: list[float] = []
    fold_rmses: list[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        if assert_disjoint_groups and groups is not None:
            tr_groups = set(groups[tr_idx].tolist())
            va_groups = set(groups[va_idx].tolist())
            overlap = tr_groups & va_groups
            assert not overlap, f"Group leakage detected in fold {fold_idx}: {overlap}"

        if use_pipeline:
            est = _make_fold_pipeline(xgb_params, seed + fold_idx)
        else:
            est = _make_xgb(xgb_params, seed + fold_idx)

        est.fit(X[tr_idx], y[tr_idx])
        preds = est.predict(X[va_idx])
        oof_pred[va_idx] = preds
        fold_maes.append(float(mean_absolute_error(y[va_idx], preds)))
        fold_rmses.append(float(root_mean_squared_error(y[va_idx], preds)))

    return RegimeResult(
        name=name,
        description=description,
        oof_mae=float(mean_absolute_error(y, oof_pred)),
        oof_rmse=float(root_mean_squared_error(y, oof_pred)),
        oof_r2=float(r2_score(y, oof_pred)),
        fold_maes=fold_maes,
        fold_rmses=fold_rmses,
        oof_pred=oof_pred,
    )


def _compute_leak_free_shap(
    X_df: pd.DataFrame,
    y: np.ndarray,
    xgb_params: dict[str, Any] | None,
    seed: int,
    max_samples: int = 300,
) -> tuple[np.ndarray, pd.DataFrame, list[str]]:
    import shap

    prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_thresh", VarianceThreshold(threshold=1e-12)),
            ("scaler", StandardScaler()),
        ]
    )
    X_trans = prep.fit_transform(X_df.to_numpy(dtype=float))
    support_mask = prep.named_steps["var_thresh"].get_support()
    kept_names = [col for col, keep in zip(X_df.columns, support_mask) if keep]

    model = _make_xgb(xgb_params, seed)
    model.fit(X_trans, y)

    rng = np.random.default_rng(seed)
    n_eval = min(max_samples, X_trans.shape[0])
    sample_idx = rng.choice(X_trans.shape[0], size=n_eval, replace=False)
    X_eval = X_trans[sample_idx]

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_eval)
    X_eval_df = pd.DataFrame(X_eval, columns=kept_names)
    return np.asarray(shap_vals), X_eval_df, kept_names


def run_leakage_experiment(
    X_df: pd.DataFrame,
    y: np.ndarray | pd.Series,
    groups: np.ndarray | pd.Series,
    n_splits: int = 5,
    xgb_params: dict[str, Any] | None = None,
    seed: int = 42,
    compute_shap: bool = True,
    shap_max_samples: int = 300,
) -> LeakageReport:
    """Compare naive pre-scaled random CV, pipeline random CV, and strict GroupKFold(chemsys)."""
    y_arr = np.asarray(y, dtype=float)
    group_arr = np.asarray(groups, dtype=str)
    unique_groups = int(np.unique(group_arr).shape[0])
    effective_splits = min(n_splits, unique_groups)
    if effective_splits < 2:
        raise ValueError(f"Need at least 2 unique chemical groups for GroupKFold, got {unique_groups}")

    X_raw = X_df.to_numpy(dtype=float)

    # Regime 1 (Anti-pattern): global imputation + scaling BEFORE splitting + random KFold# Regime 1 (Anti-pattern): global imputation + scaling BEFORE splitting + random KFold
    global_prep = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("var_thresh", VarianceThreshold(threshold=1e-12)),
            ("scaler", StandardScaler()),
        ]
    )
    X_global_leaked = global_prep.fit_transform(X_raw)
    random_kf = KFold(n_splits=effective_splits, shuffle=True, random_state=seed)
    random_splits = list(random_kf.split(X_raw, y_arr))

    res_naive = _evaluate_splits(
        name="naive_random_pre_scaled",
        description="Global scaling + Random KFold (double leakage)",
        X=X_global_leaked,
        y=y_arr,
        splits=random_splits,
        use_pipeline=False,
        xgb_params=xgb_params,
        seed=seed,
    )

    # Regime 2: fold-local Pipeline, still Random KFold (chemical family leakage remains)
    res_rand_pipe = _evaluate_splits(
        name="random_kfold_pipeline",
        description="Fold-local Pipeline + Random KFold (chemsys leakage)",
        X=X_raw,
        y=y_arr,
        splits=random_splits,
        use_pipeline=True,
        xgb_params=xgb_params,
        seed=seed,
    )

    # Regime 3 (Gold standard): fold-local Pipeline + GroupKFold by chemsys
    gkf = GroupKFold(n_splits=effective_splits)
    group_splits = list(gkf.split(X_raw, y_arr, groups=group_arr))
    res_group = _evaluate_splits(
        name="group_kfold_chemsys",
        description="Fold-local Pipeline + GroupKFold(chemsys) (leak-free)",
        X=X_raw,
        y=y_arr,
        splits=group_splits,
        use_pipeline=True,
        xgb_params=xgb_params,
        seed=seed,
        groups=group_arr,
        assert_disjoint_groups=True,
    )

    # Optimism / error inflation from using random KFold instead of GroupKFold
    if res_group.oof_mae > 1e-12:
        inflation_pct = 100.0 * (res_group.oof_mae - res_rand_pipe.oof_mae) / res_group.oof_mae
    else:
        inflation_pct = 0.0

    shap_vals: np.ndarray | None = None
    shap_df: pd.DataFrame | None = None
    feat_names = list(X_df.columns)
    if compute_shap:
        shap_vals, shap_df, feat_names = _compute_leak_free_shap(
            X_df=X_df,
            y=y_arr,
            xgb_params=xgb_params,
            seed=seed,
            max_samples=shap_max_samples,
        )

    return LeakageReport(
        regimes={
            res_naive.name: res_naive,
            res_rand_pipe.name: res_rand_pipe,
            res_group.name: res_group,
        },
        y_true=y_arr,
        leakage_inflation_pct=float(inflation_pct),
        shap_values=shap_vals,
        shap_features=shap_df,
        feature_names=feat_names,
    )

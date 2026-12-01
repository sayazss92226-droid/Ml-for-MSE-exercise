"""Discrete-pool Bayesian optimization loop using BoTorch SingleTaskGP + LogEI / UCB."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from botorch.acquisition import LogExpectedImprovement, UpperConfidenceBound
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from gpytorch.mlls import ExactMarginalLogLikelihood
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler


@dataclass
class BOBenchmarkReport:
    """Aggregated multi-trial curves comparing BO acquisitions against random search."""

    objective: str
    n_init: int
    n_iters: int
    n_trials: int
    top_k: int
    global_optimum: float
    methods: dict[str, dict[str, np.ndarray]]

    def summary_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "objective": self.objective,
            "n_init": self.n_init,
            "n_iters": self.n_iters,
            "n_trials": self.n_trials,
            "top_k": self.top_k,
            "global_optimum": float(self.global_optimum),
            "final_results": {},
        }
        for name, stats in self.methods.items():
            out["final_results"][name] = {
                "final_best_mean": float(stats["best_mean"][-1]),
                "final_best_std": float(stats["best_std"][-1]),
                "final_regret_mean": float(stats["regret_mean"][-1]),
                "final_topk_recall_mean": float(stats["recall_mean"][-1]),
                "final_topk_recall_std": float(stats["recall_std"][-1]),
            }
        return out


def prepare_bo_pool(
    X_df: pd.DataFrame,
    pca_dim: int = 12,
    seed: int = 42,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Project candidate descriptors into a well-conditioned [0, 1]^d tensor for GP modeling.

    Note: Unsupervised compression of candidate pool features X is valid in pool-based active
    learning because candidate structures/formulas exist upfront; target labels y remain strictly
    masked until queried by the acquisition loop.
    """
    X_arr = X_df.to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    var_thresh = VarianceThreshold(threshold=1e-12)
    std_scaler = StandardScaler()

    X_clean = std_scaler.fit_transform(var_thresh.fit_transform(imputer.fit_transform(X_arr)))
    eff_dim = min(pca_dim, X_clean.shape[1], max(1, X_clean.shape[0] - 1))
    if X_clean.shape[1] > eff_dim:
        pca = PCA(n_components=eff_dim, svd_solver="full", random_state=seed)
        X_proj = pca.fit_transform(X_clean)
    else:
        X_proj = X_clean

    X_unit = MinMaxScaler(feature_range=(0.0, 1.0)).fit_transform(X_proj)
    tensor = torch.tensor(X_unit, dtype=torch.float64)
    return tensor.to(device) if device is not None else tensor


def fit_gp_and_score_candidates(
    X_obs: torch.Tensor,
    y_obs_max: torch.Tensor,
    X_cand: torch.Tensor,
    acq_type: str = "log_ei",
    ucb_beta: float = 2.0,
) -> tuple[int, float, float]:
    """Fit a BoTorch SingleTaskGP and return (best_cand_pos, pred_mean, pred_std)."""
    y_col = y_obs_max.reshape(-1, 1).to(dtype=torch.float64, device=X_obs.device)
    model = SingleTaskGP(
        train_X=X_obs.to(dtype=torch.float64),
        train_Y=y_col,
        outcome_transform=Standardize(m=1),
    )
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    try:
        fit_gpytorch_mll(mll)
    except Exception:
        # Fallback if a small subset has near-constant target variance
        pass

    model.eval()
    with torch.no_grad():
        if acq_type == "greedy":
            # 纯贪心：只看预测均值 μ(x)，完全不考虑不确定性 σ(x)
            scores = model.posterior(X_cand.to(dtype=torch.float64)).mean.squeeze(-1)
        elif acq_type == "log_ei":
            acq = LogExpectedImprovement(model=model, best_f=y_col.max())
            scores = acq(X_cand.unsqueeze(1).to(dtype=torch.float64))
        elif acq_type == "ucb":
            acq = UpperConfidenceBound(model=model, beta=ucb_beta)
            scores = acq(X_cand.unsqueeze(1).to(dtype=torch.float64))
        else:
            raise ValueError(f"Unsupported acquisition type: '{acq_type}'")

        best_pos = int(torch.argmax(scores).item())
        posterior = model.posterior(X_cand[best_pos: best_pos + 1].to(dtype=torch.float64))
        pred_mean = float(posterior.mean.squeeze().item())
        pred_std = float(posterior.variance.clamp_min(1e-12).sqrt().squeeze().item())

    return best_pos, pred_mean, pred_std


def _run_single_trial(
    X_pool: torch.Tensor,
    y_raw: np.ndarray,
    objective: str,
    init_indices: np.ndarray,
    n_iters: int,
    top_k_indices: set[int],
    method: str,
    ucb_beta: float,
    trial_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sign = 1.0 if objective == "maximize" else -1.0
    y_max_space = sign * y_raw
    global_opt_max = float(np.max(y_max_space))

    observed = list(init_indices.tolist())
    observed_set = set(observed)
    rng = np.random.default_rng(trial_seed + 1000)

    best_trace = [float(np.max(y_raw[observed]) if objective == "maximize" else np.min(y_raw[observed]))]
    regret_trace = [float(global_opt_max - np.max(y_max_space[observed]))]
    recall_trace = [float(len(observed_set & top_k_indices) / len(top_k_indices))]

    n_total = X_pool.shape[0]
    for _ in range(n_iters):
        cand_indices = np.array([i for i in range(n_total) if i not in observed_set], dtype=int)
        if cand_indices.size == 0:
            break

        if method == "random":
            chosen_idx = int(rng.choice(cand_indices))
        else:
            X_obs = X_pool[observed]
            y_obs_t = torch.tensor(y_max_space[observed], dtype=torch.float64, device=X_pool.device)
            X_cand = X_pool[cand_indices]
            pos, _, _ = fit_gp_and_score_candidates(
                X_obs=X_obs,
                y_obs_max=y_obs_t,
                X_cand=X_cand,
                acq_type=method,
                ucb_beta=ucb_beta,
            )
            chosen_idx = int(cand_indices[pos])

        assert chosen_idx not in observed_set, f"Re-queried already observed index {chosen_idx}"
        observed.append(chosen_idx)
        observed_set.add(chosen_idx)

        best_val = float(np.max(y_raw[observed]) if objective == "maximize" else np.min(y_raw[observed]))
        best_trace.append(best_val)
        regret_trace.append(float(global_opt_max - np.max(y_max_space[observed])))
        recall_trace.append(float(len(observed_set & top_k_indices) / len(top_k_indices)))

    return np.asarray(best_trace), np.asarray(regret_trace), np.asarray(recall_trace)


def run_bo_benchmark(
    X_df: pd.DataFrame,
    y: np.ndarray | pd.Series,
    objective: str = "minimize",
    n_init: int = 15,
    n_iters: int = 40,
    n_trials: int = 5,
    pca_dim: int = 12,
    acquisitions: list[str] | None = None,
    ucb_beta: float = 2.0,
    top_k: int = 10,
    seed: int = 42,
    device: torch.device | None = None,
) -> BOBenchmarkReport:
    """Compare Random Search vs. BoTorch GP acquisitions across multiple random seeds."""
    y_raw = np.asarray(y, dtype=float)
    n_total = len(y_raw)
    eff_init = min(n_init, max(2, n_total - 2))
    eff_iters = min(n_iters, n_total - eff_init)
    eff_top_k = min(top_k, n_total)

    if objective == "minimize":
        top_k_idx = set(np.argsort(y_raw)[:eff_top_k].tolist())
        global_opt = float(np.min(y_raw))
    elif objective == "maximize":
        top_k_idx = set(np.argsort(-y_raw)[:eff_top_k].tolist())
        global_opt = float(np.max(y_raw))
    else:
        raise ValueError(f"objective must be 'minimize' or 'maximize', got '{objective}'")

    X_pool = prepare_bo_pool(X_df, pca_dim=pca_dim, seed=seed, device=device)
    acqs = acquisitions or ["log_ei", "ucb"]
    method_keys = ["random", *acqs]

    all_traces: dict[str, dict[str, list[np.ndarray]]] = {
        m: {"best": [], "regret": [], "recall": []} for m in method_keys
    }

    for trial in range(n_trials):
        trial_seed = seed + trial * 101
        rng = np.random.default_rng(trial_seed)
        init_idx = rng.choice(n_total, size=eff_init, replace=False)
        #pc1 = X_pool[:, 0].cpu().numpy()
        #local_pool = np.argsort(pc1)[: n_total // 3]
        #init_idx = rng.choice(local_pool, size=eff_init, replace=False)

        for m in method_keys:
            b, reg, rec = _run_single_trial(
                X_pool=X_pool,
                y_raw=y_raw,
                objective=objective,
                init_indices=init_idx,
                n_iters=eff_iters,
                top_k_indices=top_k_idx,
                method=m,
                ucb_beta=ucb_beta,
                trial_seed=trial_seed,
            )
            all_traces[m]["best"].append(b)
            all_traces[m]["regret"].append(reg)
            all_traces[m]["recall"].append(rec)
        print(f"[BO] Trial {trial + 1}/{n_trials} completed", flush=True)

    aggregated: dict[str, dict[str, np.ndarray]] = {}
    for m, d in all_traces.items():
        b_mat = np.vstack(d["best"])
        r_mat = np.vstack(d["regret"])
        c_mat = np.vstack(d["recall"])
        aggregated[m] = {
            "best_mean": b_mat.mean(axis=0),
            "best_std": b_mat.std(axis=0),
            "regret_mean": r_mat.mean(axis=0),
            "regret_std": r_mat.std(axis=0),
            "recall_mean": c_mat.mean(axis=0),
            "recall_std": c_mat.std(axis=0),
            "iters": np.arange(eff_iters + 1),
        }

    return BOBenchmarkReport(
        objective=objective,
        n_init=eff_init,
        n_iters=eff_iters,
        n_trials=n_trials,
        top_k=eff_top_k,
        global_optimum=global_opt,
        methods=aggregated,
    )

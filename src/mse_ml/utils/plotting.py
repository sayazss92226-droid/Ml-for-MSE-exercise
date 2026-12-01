"""Headless-safe publication-style Matplotlib plots for WSL2 and PyCharm."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mse_ml.bo.active_learning import BOBenchmarkReport
from mse_ml.validation.leakage import LeakageReport


def plot_leakage_comparison(report: LeakageReport, out_path: str | Path) -> Path:
    """Plot MAE/RMSE across validation regimes alongside Random vs GroupKFold parity plots."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    names = ["naive_random_pre_scaled", "random_kfold_pipeline", "group_kfold_chemsys"]
    labels = ["Naive Random\n(Pre-scaled)", "Random KFold\n(Pipeline)", "GroupKFold\n(chemsys)"]
    maes = [report.regimes[n].oof_mae for n in names]
    rmses = [report.regimes[n].oof_rmse for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=150)

    # Panel 1: Error bar comparison
    x = np.arange(len(names))
    w = 0.35
    axes[0].bar(x - w / 2, maes, width=w, label="OOF MAE", color="#2b6cb0")
    axes[0].bar(x + w / 2, rmses, width=w, label="OOF RMSE", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylabel("Error (target units)")
    axes[0].set_title(f"Leakage Error Inflation: +{report.leakage_inflation_pct:.1f}%")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.25)

    # Panels 2 & 3: Parity plots
    y_true = report.y_true
    lo, hi = float(np.min(y_true)), float(np.max(y_true))
    for ax, key, title, color in [
        (axes[1], "random_kfold_pipeline", "Random KFold (Leaked)", "#3182ce"),
        (axes[2], "group_kfold_chemsys", "GroupKFold(chemsys) (Strict)", "#2f855a"),
    ]:
        res = report.regimes[key]
        ax.scatter(y_true, res.oof_pred, s=14, alpha=0.55, color=color, edgecolors="none")
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
        ax.set_xlabel("True Target")
        ax.set_ylabel("OOF Predicted")
        ax.set_title(f"{title}\nMAE={res.oof_mae:.3f}, R²={res.oof_r2:.3f}")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_shap_summary(report: LeakageReport, out_path: str | Path, max_display: int = 15) -> Path | None:
    """Save a SHAP summary beeswarm plot for the leak-free XGBoost model."""
    if report.shap_values is None or report.shap_features is None:
        return None
    import shap

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8.5, 5.5), dpi=150)
    shap.summary_plot(
        report.shap_values,
        report.shap_features,
        max_display=max_display,
        show=False,
    )
    plt.title("SHAP Feature Attribution (Leak-Free XGBoost)")
    plt.tight_layout()
    plt.savefig(out, bbox_inches="tight")
    plt.close("all")
    return out


def plot_bo_convergence(report: BOBenchmarkReport, out_path: str | Path) -> Path:
    """Plot Best-Found Target and Top-k Recall vs. BO iterations across trials."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150)
    style_map = {
        "random": ("Random Search", "#718096", "--"),
        "greedy": ("GP + Greedy (Mean Only)", "#d69e2e", ":"),
        "log_ei": ("GP + LogEI", "#2b6cb0", "-"),
        "ucb": ("GP + UCB", "#c53030", "-."),
    }

    for key, stats in report.methods.items():
        label, color, ls = style_map.get(key, (key, "#2d3748", "-"))
        iters = stats["iters"]

        axes[0].plot(iters, stats["best_mean"], label=label, color=color, linestyle=ls, lw=2.0)
        axes[0].fill_between(
            iters,
            stats["best_mean"] - stats["best_std"],
            stats["best_mean"] + stats["best_std"],
            color=color,
            alpha=0.15,
        )

        axes[1].plot(iters, stats["recall_mean"], label=label, color=color, linestyle=ls, lw=2.0)
        axes[1].fill_between(
            iters,
            np.clip(stats["recall_mean"] - stats["recall_std"], 0.0, 1.0),
            np.clip(stats["recall_mean"] + stats["recall_std"], 0.0, 1.0),
            color=color,
            alpha=0.15,
        )

    axes[0].axhline(report.global_optimum, color="black", linestyle=":", lw=1.2, label="Global Optimum")
    axes[0].set_xlabel("BO Query Iteration")
    axes[0].set_ylabel(f"Best Found ({report.objective})")
    axes[0].set_title(f"Optimization Trajectory ({report.n_trials} trials)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel("BO Query Iteration")
    axes[1].set_ylabel(f"Top-{report.top_k} Recall")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].set_title(f"Top-{report.top_k} Discovery Recall")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out

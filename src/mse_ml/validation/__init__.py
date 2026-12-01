"""Anti-data-leakage cross-validation experiments and SHAP interpretability."""

from .leakage import LeakageReport, RegimeResult, run_leakage_experiment

__all__ = ["LeakageReport", "RegimeResult", "run_leakage_experiment"]

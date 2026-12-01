"""Run the 3-regime anti-data-leakage verification + SHAP pipeline."""

from mse_ml.cli import leakage_entry

if __name__ == "__main__":
    leakage_entry()

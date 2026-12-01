"""Configuration loading, seed management, and device resolution."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(path: str | Path, must_exist: bool = False) -> Path:
    """Resolve relative paths against PROJECT_ROOT so scripts work from any CWD (e.g. scripts/)."""
    p = Path(path)
    if p.is_absolute():
        return p
    if must_exist:
        return p if p.exists() else PROJECT_ROOT / p
    return PROJECT_ROOT / p


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = resolve_project_path(path, must_exist=True)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_global_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)

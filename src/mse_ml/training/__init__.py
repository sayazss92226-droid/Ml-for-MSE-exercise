"""Hand-written PyTorch training loops and Stage 2 GroupKFold benchmark."""

from .stage2_benchmark import ModelCVResult, Stage2BenchmarkReport, run_stage2_benchmark
from .trainer import (
    FoldTrainResult,
    TabularTensorDataset,
    TargetStandardizer,
    TrainingConfig,
    train_single_fold,
)

__all__ = [
    "FoldTrainResult",
    "ModelCVResult",
    "Stage2BenchmarkReport",
    "TabularTensorDataset",
    "TargetStandardizer",
    "TrainingConfig",
    "run_stage2_benchmark",
    "train_single_fold",
]

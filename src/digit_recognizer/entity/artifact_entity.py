"""
Artifacts: what each pipeline stage produces and hands to the next stage.

    DataIngestion -> DataValidation -> DataTransformation -> ModelTrainer -> ModelEvaluation
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DataIngestionArtifact:
    train_images_path: Path
    train_labels_path: Path
    test_images_path: Path
    test_labels_path: Path


@dataclass(frozen=True)
class DataValidationArtifact:
    is_valid: bool
    report_path: Path


@dataclass(frozen=True)
class DataTransformationArtifact:
    train_path: Path
    val_path: Path
    test_path: Path
    num_features: int


@dataclass(frozen=True)
class ModelTrainerArtifact:
    model_path: Path
    history_path: Path
    best_epoch: int
    best_val_loss: float
    best_val_accuracy: float


@dataclass(frozen=True)
class ModelEvaluationArtifact:
    metrics_path: Path
    test_accuracy: float
    test_loss: float
    is_accepted: bool


@dataclass(frozen=True)
class TuningArtifact:
    best_params_path: Path
    best_params: dict
    best_val_loss: float
    n_complete: int
    n_pruned: int


@dataclass(frozen=True)
class MonitoringArtifact:
    report_html_path: Path | None
    summary_path: Path
    status: str                    # ok | alert | insufficient_data
    alerts: list

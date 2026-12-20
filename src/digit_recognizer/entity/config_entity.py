"""
Typed configuration for each pipeline stage.

The ConfigurationManager turns config/settings.py into these immutable objects,
resolving relative paths against the project root. Components receive only the
settings they need and never read the settings module themselves, which keeps
them easy to test.
"""

from dataclasses import dataclass
from pathlib import Path

from digit_recognizer.config.settings import MonitoringSettings, ServingSettings, TuningSettings


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: Path
    mirrors: tuple[str, ...]
    files: dict[str, str]          # key (train_images, ...) -> file name
    timeout_seconds: int


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: Path
    report_path: Path
    image_height: int
    image_width: int
    num_classes: int
    expected_train_count: int
    expected_test_count: int


@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: Path
    train_path: Path
    val_path: Path
    test_path: Path
    val_size: int
    seed: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: Path
    model_path: Path
    history_path: Path
    curves_plot_path: Path
    num_classes: int
    hidden_layers: tuple[int, ...]
    activation: str
    dropout: float
    optimizer: str
    learning_rate: float
    momentum: float
    weight_decay: float
    batch_size: int
    epochs: int
    early_stopping_patience: int
    seed: int

    def hyperparameters(self) -> dict:
        """The values that define a training run (logged to MLflow)."""
        return {
            "hidden_layers": list(self.hidden_layers), "activation": self.activation,
            "dropout": self.dropout, "optimizer": self.optimizer, "learning_rate": self.learning_rate,
            "momentum": self.momentum, "weight_decay": self.weight_decay, "batch_size": self.batch_size,
            "max_epochs": self.epochs, "early_stopping_patience": self.early_stopping_patience,
            "seed": self.seed,
        }


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: Path
    metrics_path: Path
    confusion_matrix_plot_path: Path
    mistakes_plot_path: Path
    reference_path: Path           # test-set prediction profile, the baseline for monitoring
    min_test_accuracy: float


@dataclass(frozen=True)
class TuningConfig:
    root_dir: Path
    best_params_path: Path
    trials_path: Path
    storage_url: str               # Optuna study database (lets a study be resumed)
    search: TuningSettings
    seed: int


@dataclass(frozen=True)
class MlflowConfig:
    enabled: bool
    tracking_uri: str
    artifact_location: str
    experiment_name: str
    tuning_experiment_name: str
    registered_model_name: str
    champion_alias: str


@dataclass(frozen=True)
class ServingConfig:
    model_path: Path
    prediction_db_path: Path
    metrics_dir: Path
    settings: ServingSettings


@dataclass(frozen=True)
class MonitoringConfig:
    root_dir: Path
    prediction_db_path: Path
    metrics_dir: Path
    reference_path: Path
    test_metrics_path: Path
    settings: MonitoringSettings

"""
ALL project inputs live in this one file.

Edit the values below to change paths, the model, training, tuning, tracking,
serving or monitoring. Nothing else in the code base hard-codes these values.

    SETTINGS = Settings()      <- the single instance every module reads

After hyperparameter tuning, `python main.py train --best-params` overlays the
values found in artifacts/tuning/best_params.json on top of ModelSettings and
TrainingSettings below, without editing this file.
"""

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DataSettings:
    # Mirrors are tried in order until one works
    mirrors: tuple[str, ...] = (
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
    )
    files: tuple[tuple[str, str], ...] = (
        ("train_images", "train-images-idx3-ubyte.gz"),
        ("train_labels", "train-labels-idx1-ubyte.gz"),
        ("test_images", "t10k-images-idx3-ubyte.gz"),
        ("test_labels", "t10k-labels-idx1-ubyte.gz"),
    )
    download_timeout_seconds: int = 30

    # Validation expectations
    image_height: int = 28
    image_width: int = 28
    num_classes: int = 10
    expected_train_count: int = 60_000
    expected_test_count: int = 10_000

    # Images held out from the training set for validation
    val_size: int = 5_000


# ---------------------------------------------------------------------------
# Model architecture (fixed values; tuning searches over TuningSettings instead)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSettings:
    hidden_layers: tuple[int, ...] = (256, 128)   # one entry per hidden Dense layer
    activation: str = "relu"                      # relu | sigmoid | tanh
    dropout: float = 0.2                          # 0 disables dropout


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainingSettings:
    optimizer: str = "sgd"              # sgd | adam
    learning_rate: float = 0.05
    momentum: float = 0.9               # sgd only
    weight_decay: float = 1e-4          # L2 regularization strength
    batch_size: int = 64
    # Epochs are NOT tuned: set a generous maximum and let early stopping
    # pick the best epoch (it restores the best weights automatically).
    max_epochs: int = 50
    early_stopping_patience: int = 5


# ---------------------------------------------------------------------------
# Hyperparameter tuning (Optuna)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TuningSettings:
    n_trials: int = 20
    timeout_minutes: int | None = None          # stop after this long even if trials remain
    study_name: str = "digit-recognizer-ann"
    metric: str = "val_loss"                    # minimized; reported every epoch for pruning

    # Faster trials: shorter training per trial. The final model is retrained
    # with TrainingSettings.max_epochs.
    max_epochs_per_trial: int = 15
    patience_per_trial: int = 3

    # Pruning: stop clearly-bad trials early (Median pruner)
    pruning_warmup_epochs: int = 3              # never prune before this epoch
    pruning_startup_trials: int = 5             # first N trials always run fully

    # ----- search space -----
    n_layers: tuple[int, int] = (1, 3)                    # min, max hidden layers
    layer_widths: tuple[int, ...] = (64, 128, 256, 512)   # choices for each layer
    activations: tuple[str, ...] = ("relu", "tanh")
    dropout: tuple[float, float] = (0.0, 0.5)
    optimizers: tuple[str, ...] = ("sgd", "adam")
    learning_rate_sgd: tuple[float, float] = (1e-3, 1e-1)     # log scale
    learning_rate_adam: tuple[float, float] = (1e-4, 1e-2)    # log scale
    momentum: tuple[float, float] = (0.5, 0.95)
    weight_decay: tuple[float, float] = (1e-6, 1e-3)          # log scale
    batch_sizes: tuple[int, ...] = (32, 64, 128)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EvaluationSettings:
    min_test_accuracy: float = 0.97     # model is "accepted" (and registered) only above this


# ---------------------------------------------------------------------------
# Experiment tracking and model registry (MLflow)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MlflowSettings:
    enabled: bool = True
    # None = local SQLite database in the project root (mlflow.db).
    # For a shared server use e.g. "http://mlflow.mycompany.com:5000".
    tracking_uri: str | None = None
    experiment_name: str = "digit-recognizer-ann"
    tuning_experiment_name: str = "digit-recognizer-ann-tuning"
    registered_model_name: str = "digit-recognizer-ann"
    # Alias given to an accepted model; serving can load "models:/<name>@champion"
    champion_alias: str = "champion"


# ---------------------------------------------------------------------------
# Serving (FastAPI)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ServingSettings:
    host: str = "0.0.0.0"
    port: int = 8000
    model_source: str = "local"         # local = artifacts/model_trainer/model.npz | mlflow = registry champion
    max_upload_bytes: int = 5_000_000   # reject larger image uploads
    max_batch_size: int = 256           # max images per /predict request
    store_inputs: bool = True           # keep input pixels for later evaluation/retraining


# ---------------------------------------------------------------------------
# Production monitoring (Evidently + feedback)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MonitoringSettings:
    window_days: int = 7                    # look at predictions from the last N days
    min_samples: int = 50                   # skip the drift check below this many predictions
    drift_share_threshold: float = 0.5      # alert if >= this share of monitored columns drift
    max_accuracy_drop: float = 0.03         # alert if live accuracy < test accuracy - this
    low_confidence: float = 0.6             # a prediction below this confidence is "uncertain"
    max_low_confidence_rate: float = 0.15   # alert if more predictions than this are uncertain


# ---------------------------------------------------------------------------
# Paths (relative to the project root)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PathSettings:
    artifacts_dir: str = "artifacts"
    logs_dir: str = "logs"
    data_ingestion_dir: str = "artifacts/data_ingestion"
    data_validation_dir: str = "artifacts/data_validation"
    data_transformation_dir: str = "artifacts/data_transformation"
    model_trainer_dir: str = "artifacts/model_trainer"
    model_evaluation_dir: str = "artifacts/model_evaluation"
    tuning_dir: str = "artifacts/tuning"
    # production: everything the deployed API produces
    prediction_db: str = "production/predictions.db"    # prediction log (source of truth for monitoring)
    production_metrics_dir: str = "production/metrics"  # daily CSVs: predictions, feedback, daily metrics
    monitoring_dir: str = "production/reports"          # Evidently HTML reports + monitoring summaries
    mlflow_db: str = "mlflow.db"
    mlflow_artifacts_dir: str = "mlartifacts"


# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    seed: int = 42
    paths: PathSettings = field(default_factory=PathSettings)
    data: DataSettings = field(default_factory=DataSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    training: TrainingSettings = field(default_factory=TrainingSettings)
    tuning: TuningSettings = field(default_factory=TuningSettings)
    evaluation: EvaluationSettings = field(default_factory=EvaluationSettings)
    mlflow: MlflowSettings = field(default_factory=MlflowSettings)
    serving: ServingSettings = field(default_factory=ServingSettings)
    monitoring: MonitoringSettings = field(default_factory=MonitoringSettings)


SETTINGS = Settings()

"""Turns config/settings.py into validated, typed config objects for each stage."""

import dataclasses
from pathlib import Path

from digit_recognizer.config.settings import SETTINGS, Settings
from digit_recognizer.constants import PROJECT_ROOT
from digit_recognizer.entity.config_entity import (
    DataIngestionConfig,
    DataTransformationConfig,
    DataValidationConfig,
    MlflowConfig,
    ModelEvaluationConfig,
    ModelTrainerConfig,
    MonitoringConfig,
    ServingConfig,
    TuningConfig,
)
from digit_recognizer.exception import ConfigurationError
from digit_recognizer.logger import get_logger
from digit_recognizer.nn.layers import ACTIVATIONS
from digit_recognizer.utils.common import create_directories, load_json

logger = get_logger(__name__)

# Hyperparameters that tuning may override (and that best_params.json may contain)
TUNABLE_KEYS = {"hidden_layers", "activation", "dropout", "optimizer", "learning_rate",
                "momentum", "weight_decay", "batch_size"}


class ConfigurationManager:
    def __init__(self, settings: Settings = SETTINGS, project_root: Path = PROJECT_ROOT) -> None:
        self.settings = settings
        self.project_root = Path(project_root)
        self._validate(settings)

    # ------------------------------------------------------------------
    def _dir(self, relative: str) -> Path:
        path = self.project_root / relative
        create_directories(path)
        return path

    def _file(self, relative: str) -> Path:
        path = self.project_root / relative
        create_directories(path.parent)
        return path

    @staticmethod
    def _validate(s: Settings) -> None:
        """Catch bad settings at start-up instead of halfway through training."""
        problems = []
        if s.model.activation not in ACTIVATIONS:
            problems.append(f"model.activation '{s.model.activation}' not in {list(ACTIVATIONS)}")
        if not s.model.hidden_layers or any(h <= 0 for h in s.model.hidden_layers):
            problems.append("model.hidden_layers must be a non-empty tuple of positive ints")
        if not 0 <= s.model.dropout < 1:
            problems.append("model.dropout must be in [0, 1)")
        if s.training.optimizer not in ("sgd", "adam"):
            problems.append("training.optimizer must be 'sgd' or 'adam'")
        if s.training.learning_rate <= 0:
            problems.append("training.learning_rate must be > 0")
        if s.training.batch_size <= 0 or s.training.max_epochs <= 0:
            problems.append("training.batch_size and training.max_epochs must be > 0")
        if not 0 < s.data.val_size < s.data.expected_train_count:
            problems.append("data.val_size must be between 1 and the training set size")
        if s.tuning.n_trials <= 0:
            problems.append("tuning.n_trials must be > 0")
        lo, hi = s.tuning.n_layers
        if not 1 <= lo <= hi:
            problems.append("tuning.n_layers must be (min, max) with 1 <= min <= max")
        if s.serving.model_source not in ("local", "mlflow"):
            problems.append("serving.model_source must be 'local' or 'mlflow'")
        if problems:
            raise ConfigurationError("Invalid settings in config/settings.py: " + "; ".join(problems))

    # ----- pipeline stages ------------------------------------------------
    def get_data_ingestion_config(self) -> DataIngestionConfig:
        d = self.settings.data
        return DataIngestionConfig(
            root_dir=self._dir(self.settings.paths.data_ingestion_dir),
            mirrors=tuple(d.mirrors),
            files=dict(d.files),
            timeout_seconds=d.download_timeout_seconds,
        )

    def get_data_validation_config(self) -> DataValidationConfig:
        d = self.settings.data
        root = self._dir(self.settings.paths.data_validation_dir)
        return DataValidationConfig(
            root_dir=root,
            report_path=root / "validation_report.json",
            image_height=d.image_height,
            image_width=d.image_width,
            num_classes=d.num_classes,
            expected_train_count=d.expected_train_count,
            expected_test_count=d.expected_test_count,
        )

    def get_data_transformation_config(self) -> DataTransformationConfig:
        root = self._dir(self.settings.paths.data_transformation_dir)
        return DataTransformationConfig(
            root_dir=root,
            train_path=root / "train.npz",
            val_path=root / "val.npz",
            test_path=root / "test.npz",
            val_size=self.settings.data.val_size,
            seed=self.settings.seed,
        )

    def get_model_trainer_config(self, overrides: dict | None = None) -> ModelTrainerConfig:
        """
        Build the trainer config from settings.py. `overrides` (e.g. the best
        hyperparameters found by tuning) replace individual values.
        """
        s, root = self.settings, self._dir(self.settings.paths.model_trainer_dir)
        config = ModelTrainerConfig(
            root_dir=root,
            model_path=root / "model.npz",
            history_path=root / "history.json",
            curves_plot_path=root / "training_curves.png",
            num_classes=s.data.num_classes,
            hidden_layers=tuple(s.model.hidden_layers),
            activation=s.model.activation,
            dropout=s.model.dropout,
            optimizer=s.training.optimizer,
            learning_rate=s.training.learning_rate,
            momentum=s.training.momentum,
            weight_decay=s.training.weight_decay,
            batch_size=s.training.batch_size,
            epochs=s.training.max_epochs,
            early_stopping_patience=s.training.early_stopping_patience,
            seed=s.seed,
        )
        if overrides:
            unknown = set(overrides) - TUNABLE_KEYS - {"epochs", "early_stopping_patience"}
            if unknown:
                raise ConfigurationError(f"Unknown hyperparameter overrides: {sorted(unknown)}")
            values = dict(overrides)
            if "hidden_layers" in values:
                values["hidden_layers"] = tuple(int(h) for h in values["hidden_layers"])
            config = dataclasses.replace(config, **values)
        return config

    def get_model_evaluation_config(self) -> ModelEvaluationConfig:
        root = self._dir(self.settings.paths.model_evaluation_dir)
        return ModelEvaluationConfig(
            root_dir=root,
            metrics_path=root / "metrics.json",
            confusion_matrix_plot_path=root / "confusion_matrix.png",
            mistakes_plot_path=root / "mistakes.png",
            reference_path=root / "reference.csv",
            min_test_accuracy=self.settings.evaluation.min_test_accuracy,
        )

    # ----- MLOps ----------------------------------------------------------
    def get_tuning_config(self) -> TuningConfig:
        root = self._dir(self.settings.paths.tuning_dir)
        return TuningConfig(
            root_dir=root,
            best_params_path=root / "best_params.json",
            trials_path=root / "trials.csv",
            storage_url=f"sqlite:///{(root / 'optuna.db').as_posix()}",
            search=self.settings.tuning,
            seed=self.settings.seed,
        )

    def load_best_params(self) -> dict:
        """Hyperparameters saved by the last tuning run."""
        path = self.get_tuning_config().best_params_path
        if not path.exists():
            raise ConfigurationError(f"No tuning results at {path}. Run `python main.py tune` first.")
        params = load_json(path)["params"]
        return {k: v for k, v in params.items() if k in TUNABLE_KEYS}

    def get_mlflow_config(self) -> MlflowConfig:
        m, p = self.settings.mlflow, self.settings.paths
        tracking_uri = m.tracking_uri or f"sqlite:///{self._file(p.mlflow_db).as_posix()}"
        return MlflowConfig(
            enabled=m.enabled,
            tracking_uri=tracking_uri,
            artifact_location=self._dir(p.mlflow_artifacts_dir).as_uri(),
            experiment_name=m.experiment_name,
            tuning_experiment_name=m.tuning_experiment_name,
            registered_model_name=m.registered_model_name,
            champion_alias=m.champion_alias,
        )

    def get_serving_config(self) -> ServingConfig:
        return ServingConfig(
            model_path=self.project_root / self.settings.paths.model_trainer_dir / "model.npz",
            prediction_db_path=self._file(self.settings.paths.prediction_db),
            metrics_dir=self._dir(self.settings.paths.production_metrics_dir),
            settings=self.settings.serving,
        )

    def get_monitoring_config(self) -> MonitoringConfig:
        evaluation_dir = self.project_root / self.settings.paths.model_evaluation_dir
        return MonitoringConfig(
            root_dir=self._dir(self.settings.paths.monitoring_dir),
            prediction_db_path=self._file(self.settings.paths.prediction_db),
            metrics_dir=self._dir(self.settings.paths.production_metrics_dir),
            reference_path=evaluation_dir / "reference.csv",
            test_metrics_path=evaluation_dir / "metrics.json",
            settings=self.settings.monitoring,
        )

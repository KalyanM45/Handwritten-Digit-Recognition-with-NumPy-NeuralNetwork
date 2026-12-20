"""
Training pipeline: runs the stages in order, passing each stage's artifact to the next.

    1 ingestion -> 2 validation -> 3 transformation -> 4 training -> 5 evaluation

The whole run is one MLflow run: hyperparameters, per-epoch metrics, test
metrics, plots and the model are logged, and an accepted model is registered
in the Model Registry as the new champion.

TuningPipeline runs stages 1-3 and then the Optuna search instead of training.
"""

import time
from collections.abc import Callable
from datetime import datetime
from typing import TypeVar

from digit_recognizer.components.data_ingestion import DataIngestion
from digit_recognizer.components.data_transformation import DataTransformation
from digit_recognizer.components.data_validation import DataValidation
from digit_recognizer.components.hyperparameter_tuner import HyperparameterTuner
from digit_recognizer.components.model_evaluation import ModelEvaluation
from digit_recognizer.components.model_trainer import ModelTrainer
from digit_recognizer.config.configuration import ConfigurationManager
from digit_recognizer.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    ModelEvaluationArtifact,
    TuningArtifact,
)
from digit_recognizer.exception import DigitRecognizerException
from digit_recognizer.logger import get_logger
from digit_recognizer.tracking import ExperimentTracker
from digit_recognizer.tracking.mlflow_tracker import git_commit
from digit_recognizer.utils.common import file_hash

logger = get_logger(__name__)
T = TypeVar("T")


def run_stage(name: str, stage: Callable[[], T]) -> T:
    logger.info(f">>> {name} started")
    start = time.perf_counter()
    try:
        result = stage()
    except DigitRecognizerException as e:
        logger.error(f"<<< {name} FAILED: {e}")
        logger.debug("Full traceback:", exc_info=True)  # traceback goes to the log file only
        raise
    logger.info(f"<<< {name} completed in {time.perf_counter() - start:.1f}s")
    logger.debug(f"{name} artifact: {result}")
    return result


def prepare_data(cm: ConfigurationManager, total: int = 5) -> tuple[DataIngestionArtifact, DataTransformationArtifact]:
    """Stages 1-3, shared by training and tuning."""
    ingestion = run_stage(f"1/{total} Data ingestion",
                          lambda: DataIngestion(cm.get_data_ingestion_config()).initiate())
    validation = run_stage(f"2/{total} Data validation",
                           lambda: DataValidation(cm.get_data_validation_config(), ingestion).initiate())
    transformation = run_stage(
        f"3/{total} Data transformation",
        lambda: DataTransformation(cm.get_data_transformation_config(), ingestion, validation).initiate())
    return ingestion, transformation


def data_version(ingestion: DataIngestionArtifact) -> str:
    return file_hash(ingestion.train_images_path, ingestion.train_labels_path,
                     ingestion.test_images_path, ingestion.test_labels_path)


class TrainingPipeline:
    def __init__(self, config_manager: ConfigurationManager | None = None,
                 use_best_params: bool = False) -> None:
        self.config_manager = config_manager or ConfigurationManager()
        self.use_best_params = use_best_params

    def run(self) -> ModelEvaluationArtifact:
        cm = self.config_manager
        overrides = cm.load_best_params() if self.use_best_params else None
        trainer_config = cm.get_model_trainer_config(overrides)
        if overrides:
            logger.info(f"Using tuned hyperparameters from best_params.json: {overrides}")

        tracker = ExperimentTracker(cm.get_mlflow_config())
        logger.info("=" * 25 + " Training pipeline started " + "=" * 25)
        start = time.perf_counter()

        with tracker.start_run(f"train-{datetime.now():%Y%m%d-%H%M%S}", tags={"stage": "training"}):
            ingestion, transformation = prepare_data(cm)
            tracker.set_tags({"data_version": data_version(ingestion), "git_commit": git_commit(),
                              "params_source": "tuning" if overrides else "settings.py"})
            tracker.log_params(trainer_config.hyperparameters())

            trainer = run_stage(
                "4/5 Model training",
                lambda: ModelTrainer(trainer_config, transformation,
                                     callbacks=[tracker.epoch_callback()]).initiate())
            evaluation = run_stage(
                "5/5 Model evaluation",
                lambda: ModelEvaluation(cm.get_model_evaluation_config(), transformation, trainer).initiate())

            self._track_results(tracker, cm, trainer_config, trainer, evaluation)

        logger.info("=" * 25 + f" Training pipeline finished in {time.perf_counter() - start:.1f}s " + "=" * 25)
        return evaluation

    @staticmethod
    def _track_results(tracker, cm, trainer_config, trainer, evaluation) -> None:
        eval_config = cm.get_model_evaluation_config()
        tracker.log_metrics({"best_epoch": trainer.best_epoch, "best_val_loss": trainer.best_val_loss,
                             "best_val_accuracy": trainer.best_val_accuracy,
                             "test_accuracy": evaluation.test_accuracy, "test_loss": evaluation.test_loss})
        tracker.set_tags({"accepted": evaluation.is_accepted, "model_version": file_hash(trainer.model_path)})
        tracker.log_artifacts(trainer_config.history_path, trainer_config.curves_plot_path,
                              eval_config.metrics_path, eval_config.confusion_matrix_plot_path,
                              eval_config.mistakes_plot_path, eval_config.reference_path,
                              cm.get_data_validation_config().report_path, artifact_path="reports")
        tracker.log_model(
            trainer.model_path, register=evaluation.is_accepted,
            description=f"test accuracy {evaluation.test_accuracy:.4f}, "
                        f"layers {list(trainer_config.hidden_layers)}, best epoch {trainer.best_epoch}")
        if not evaluation.is_accepted:
            logger.warning("Model not accepted, so it was NOT registered as the champion")


class TuningPipeline:
    def __init__(self, config_manager: ConfigurationManager | None = None, n_trials: int | None = None) -> None:
        self.config_manager = config_manager or ConfigurationManager()
        self.n_trials = n_trials

    def run(self) -> TuningArtifact:
        cm = self.config_manager
        logger.info("=" * 25 + " Hyperparameter tuning started " + "=" * 25)
        start = time.perf_counter()
        _, transformation = prepare_data(cm, total=4)
        tracker = ExperimentTracker(cm.get_mlflow_config())
        result = run_stage(
            "4/4 Hyperparameter search",
            lambda: HyperparameterTuner(cm.get_tuning_config(), cm.get_model_trainer_config(), transformation,
                                        tracker, n_trials=self.n_trials).initiate())
        logger.info("=" * 25 + f" Tuning finished in {time.perf_counter() - start:.1f}s " + "=" * 25)
        return result

"""
Experiment tracking and model registry with MLflow.

Every training run and every tuning trial records:
    params     the hyperparameters (hidden_layers, learning_rate, ...)
    metrics    train/val loss and accuracy per epoch, test accuracy at the end
    artifacts  training curves, confusion matrix, metrics.json, the model itself
    tags       data hash, git commit (if any), stage

Accepted models are registered in the Model Registry and given the "champion"
alias, which the API can serve directly (ServingSettings.model_source = "mlflow").

Browse everything with:   python main.py ui     (or: mlflow ui --backend-store-uri <tracking_uri>)

Tracking must never break training: if MLflow fails, a warning is logged and
training carries on.
"""

import contextlib
import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

from digit_recognizer.entity.config_entity import MlflowConfig
from digit_recognizer.logger import get_logger

logger = get_logger(__name__)


class ExperimentTracker:
    def __init__(self, config: MlflowConfig) -> None:
        self.config = config
        self.enabled = config.enabled
        self._mlflow = None
        if self.enabled:
            try:
                import mlflow

                mlflow.set_tracking_uri(config.tracking_uri)
                self._mlflow = mlflow
            except Exception as e:  # missing package, bad URI, ...
                self._disable("MLflow could not be initialised", e)

    def _disable(self, reason: str, error: Exception) -> None:
        logger.warning(f"{reason}: {error!r}. Experiment tracking is OFF for this run.")
        self.enabled = False

    def _safe(self, action: str, fn, *args, **kwargs):
        """Run an MLflow call; log a warning instead of crashing if it fails."""
        if not self.enabled:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            logger.warning(f"MLflow: could not {action}: {e!r}")
            return None

    # ------------------------------------------------------------------
    def _use_experiment(self, name: str) -> None:
        mlflow = self._mlflow
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=self.config.artifact_location)
        mlflow.set_experiment(name)

    @contextlib.contextmanager
    def start_run(self, run_name: str, experiment_name: str | None = None, nested: bool = False,
                  tags: dict | None = None) -> Iterator[object | None]:
        """Context manager around mlflow.start_run; yields None when tracking is off."""
        if not self.enabled:
            yield None
            return
        try:
            if not nested:
                self._use_experiment(experiment_name or self.config.experiment_name)
            run = self._mlflow.start_run(run_name=run_name, nested=nested, tags=tags)
        except Exception as e:
            self._disable("MLflow could not start a run", e)
            yield None
            return

        status = "FINISHED"
        try:
            yield run
        except BaseException:
            status = "FAILED"
            raise
        finally:
            self._safe("end the run", self._mlflow.end_run, status=status)

    # ------------------------------------------------------------------
    def log_params(self, params: dict) -> None:
        clean = {k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v for k, v in params.items()}
        self._safe("log params", self._mlflow.log_params, clean) if self.enabled else None

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        if self.enabled:
            self._safe("log metrics", self._mlflow.log_metrics,
                       {k: float(v) for k, v in metrics.items()}, step=step)

    def set_tags(self, tags: dict) -> None:
        if self.enabled:
            self._safe("set tags", self._mlflow.set_tags, {k: str(v) for k, v in tags.items()})

    def log_artifacts(self, *paths: Path, artifact_path: str | None = None) -> None:
        for path in paths:
            if path and Path(path).exists() and self.enabled:
                self._safe(f"log artifact {path}", self._mlflow.log_artifact, str(path), artifact_path)

    def epoch_callback(self):
        """ModelTrainer callback: log the per-epoch metrics so MLflow draws the learning curves."""
        def callback(epoch: int, metrics: dict) -> None:
            self.log_metrics(metrics, step=epoch)
        return callback

    # ------------------------------------------------------------------
    def log_model(self, model_path: Path, register: bool, description: str = "") -> int | None:
        """
        Store the model with the run (as an MLflow pyfunc model, so MLflow tools can
        load it) and, if `register`, create a new version in the Model Registry and
        point the champion alias at it. Returns the registered version number.
        """
        if not self.enabled:
            return None

        def _log() -> int | None:
            from digit_recognizer.tracking.pyfunc_model import log_pyfunc_model

            model_info = log_pyfunc_model(self._mlflow, Path(model_path))
            if not register:
                return None
            version = self._mlflow.register_model(model_info.model_uri, self.config.registered_model_name)
            client = self._mlflow.MlflowClient()
            client.set_registered_model_alias(self.config.registered_model_name,
                                              self.config.champion_alias, version.version)
            if description:
                client.update_model_version(self.config.registered_model_name, version.version, description)
            logger.info(f"Registered model '{self.config.registered_model_name}' version {version.version} "
                        f"as @{self.config.champion_alias}")
            return int(version.version)

        return self._safe("log/register the model", _log)

    def download_champion(self, destination: Path) -> tuple[Path, str]:
        """
        Download the current champion model from the registry.
        Returns (path to model.npz, "name@alias vN"). Raises if it cannot be found.
        """
        mlflow = self._mlflow
        if mlflow is None:
            raise RuntimeError("MLflow is not enabled")
        name, alias = self.config.registered_model_name, self.config.champion_alias
        version = mlflow.MlflowClient().get_model_version_by_alias(name, alias)
        local_dir = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}@{alias}", dst_path=str(destination)))
        matches = list(local_dir.rglob("model.npz"))
        if not matches:
            raise FileNotFoundError(f"model.npz not found in registry model {name}@{alias}")
        return matches[0], f"{name}@{alias} v{version.version}"


def git_commit() -> str:
    """Current git commit, so every run can be traced back to the exact code."""
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else "not-committed"
    except Exception:
        return "unknown"

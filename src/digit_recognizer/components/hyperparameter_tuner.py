"""
Hyperparameter tuning with Optuna.

Question: which architecture (layers, widths) and training settings are best?
Answer:   try many combinations, score each on the VALIDATION set, keep the best.

    TPE sampler   learns from finished trials which regions of the search space
                  look promising and samples there more (smarter than grid/random)
    Median pruner stops a trial early when its validation loss at epoch k is
                  worse than the median of earlier trials at epoch k
    Epochs        not searched: each trial uses early stopping, and the best
                  epoch is recorded

The test set is NOT used here, so the final test accuracy stays an honest estimate.
Every trial is an MLflow child run under one parent "tuning" run.
The study is stored in artifacts/tuning/optuna.db, so running `tune` again adds
more trials to the same study instead of starting over.

Output: artifacts/tuning/best_params.json -> used by `python main.py train --best-params`.
"""

import dataclasses
import time
import warnings
from datetime import datetime

import numpy as np

from digit_recognizer.components.model_trainer import ModelTrainer
from digit_recognizer.entity.artifact_entity import DataTransformationArtifact, TuningArtifact
from digit_recognizer.entity.config_entity import ModelTrainerConfig, TuningConfig
from digit_recognizer.exception import DigitRecognizerException, HyperparameterTuningError, ModelTrainingError
from digit_recognizer.logger import get_logger
from digit_recognizer.tracking import ExperimentTracker
from digit_recognizer.utils.common import load_arrays, save_json

logger = get_logger(__name__)


class HyperparameterTuner:
    def __init__(self, config: TuningConfig, base_trainer_config: ModelTrainerConfig,
                 transformation_artifact: DataTransformationArtifact, tracker: ExperimentTracker,
                 n_trials: int | None = None) -> None:
        self.config = config
        self.search = config.search
        self.base_trainer_config = base_trainer_config
        self.transformation_artifact = transformation_artifact
        self.tracker = tracker
        self.n_trials = n_trials or self.search.n_trials

    # ------------------------------------------------------------------
    def initiate(self) -> TuningArtifact:
        try:
            import optuna
        except ImportError as e:
            raise HyperparameterTuningError("optuna is not installed: pip install optuna", e) from e

        try:
            optuna.logging.set_verbosity(optuna.logging.WARNING)   # we log each trial ourselves
            train = load_arrays(self.transformation_artifact.train_path)
            val = load_arrays(self.transformation_artifact.val_path)
            self._data = (train["X"], train["y"], val["X"], val["y"])

            study = optuna.create_study(
                study_name=self.search.study_name,
                storage=self.config.storage_url,
                load_if_exists=True,
                direction="minimize",
                sampler=optuna.samplers.TPESampler(seed=self.config.seed),
                pruner=optuna.pruners.MedianPruner(n_startup_trials=self.search.pruning_startup_trials,
                                                   n_warmup_steps=self.search.pruning_warmup_epochs),
            )
            previous = len(study.trials)
            logger.info(f"Optuna study '{study.study_name}': {previous} earlier trial(s), running {self.n_trials} more "
                        f"(max {self.search.max_epochs_per_trial} epochs each, pruning on)")

            run_name = f"tuning-{datetime.now():%Y%m%d-%H%M%S}"
            with self.tracker.start_run(run_name, experiment_name=self.tracker.config.tuning_experiment_name,
                                        tags={"stage": "tuning"}):
                self.tracker.log_params({"n_trials": self.n_trials, "sampler": "TPE", "pruner": "Median",
                                         "max_epochs_per_trial": self.search.max_epochs_per_trial,
                                         "search_space": dataclasses.asdict(self.search)})
                timeout = self.search.timeout_minutes * 60 if self.search.timeout_minutes else None
                study.optimize(self._objective, n_trials=self.n_trials, timeout=timeout, catch=())
                return self._finish(study, optuna)
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise HyperparameterTuningError("Hyperparameter tuning failed", e) from e

    # ------------------------------------------------------------------
    def suggest(self, trial) -> dict:
        """Sample one combination from the search space in TuningSettings."""
        s = self.search
        n_layers = trial.suggest_int("n_layers", *s.n_layers)
        hidden = [trial.suggest_categorical(f"units_layer{i + 1}", list(s.layer_widths)) for i in range(n_layers)]
        optimizer = trial.suggest_categorical("optimizer", list(s.optimizers))
        lr_range = s.learning_rate_sgd if optimizer == "sgd" else s.learning_rate_adam
        params = {
            "hidden_layers": hidden,
            "activation": trial.suggest_categorical("activation", list(s.activations)),
            "dropout": trial.suggest_float("dropout", *s.dropout),
            "optimizer": optimizer,
            "learning_rate": trial.suggest_float(f"learning_rate_{optimizer}", *lr_range, log=True),
            "weight_decay": trial.suggest_float("weight_decay", *s.weight_decay, log=True),
            "batch_size": trial.suggest_categorical("batch_size", list(s.batch_sizes)),
        }
        if optimizer == "sgd":
            params["momentum"] = trial.suggest_float("momentum", *s.momentum)
        return params

    def _objective(self, trial) -> float:
        import optuna

        params = self.suggest(trial)
        config = dataclasses.replace(
            self.base_trainer_config,
            **{**params, "hidden_layers": tuple(params["hidden_layers"])},
            epochs=self.search.max_epochs_per_trial,
            early_stopping_patience=self.search.patience_per_trial,
        )
        pruned = {"flag": False}

        def pruning_callback(epoch: int, metrics: dict) -> bool:
            trial.report(metrics[self.search.metric], step=epoch)
            if trial.should_prune():
                pruned["flag"] = True
                return True   # stop this trial's training
            return False

        start = time.perf_counter()
        # Pruned/failed trials are raised AFTER the MLflow run closes, so the run itself ends cleanly
        with self.tracker.start_run(f"trial-{trial.number}", nested=True, tags={"stage": "tuning-trial"}):
            self.tracker.log_params({**params, "trial": trial.number})
            trainer = ModelTrainer(config, callbacks=[self.tracker.epoch_callback(), pruning_callback])
            try:
                model, history = trainer.train(*self._data, verbose=False)
            except ModelTrainingError as e:   # e.g. diverged (NaN loss) with a too-high learning rate
                logger.info(f"trial {trial.number:3d} | failed   | {e.message} | {self._describe(params)}")
                self.tracker.set_tags({"state": "failed"})
                history = None

            if history is not None:
                best = history["best_epoch"]
                val_loss, val_acc = history["val_loss"][best - 1], history["val_accuracy"][best - 1]
                trial.set_user_attr("best_epoch", best)
                trial.set_user_attr("val_accuracy", val_acc)
                trial.set_user_attr("num_parameters", model.num_parameters)
                trial.set_user_attr("seconds", round(time.perf_counter() - start, 1))
                self.tracker.log_metrics({"best_val_loss": val_loss, "best_val_accuracy": val_acc,
                                          "best_epoch": best})
                state = "pruned" if pruned["flag"] else "complete"
                self.tracker.set_tags({"state": state})
                logger.info(f"trial {trial.number:3d} | {state:8s} | val loss {val_loss:.4f} acc {val_acc:.4f} "
                            f"| epoch {best:2d}/{len(history['val_loss'])} | {time.perf_counter() - start:5.1f}s "
                            f"| {self._describe(params)}")

        if history is None or pruned["flag"]:
            raise optuna.TrialPruned()
        return val_loss

    @staticmethod
    def _describe(params: dict) -> str:
        layers = "-".join(map(str, params["hidden_layers"]))
        extra = f" mom={params['momentum']:.2f}" if "momentum" in params else ""
        return (f"[{layers}] {params['activation']} drop={params['dropout']:.2f} {params['optimizer']} "
                f"lr={params['learning_rate']:.2e}{extra} wd={params['weight_decay']:.1e} bs={params['batch_size']}")

    # ------------------------------------------------------------------
    def _finish(self, study, optuna) -> TuningArtifact:
        states = [t.state for t in study.trials]
        complete = states.count(optuna.trial.TrialState.COMPLETE)
        pruned = states.count(optuna.trial.TrialState.PRUNED)
        if complete == 0:
            raise HyperparameterTuningError("No trial completed - widen the search space or raise n_trials")

        best = study.best_trial
        params = self._trainer_params(best.params)
        result = {
            "params": params,
            "best_val_loss": round(best.value, 5),
            "best_val_accuracy": round(best.user_attrs.get("val_accuracy", float("nan")), 5),
            "best_epoch": best.user_attrs.get("best_epoch"),
            "num_parameters": best.user_attrs.get("num_parameters"),
            "trial_number": best.number,
            "trials": {"total": len(study.trials), "complete": complete, "pruned": pruned},
            "note": "Selected on the validation set. Retrain with `python main.py train --best-params`.",
        }
        save_json(self.config.best_params_path, result)
        study.trials_dataframe().to_csv(self.config.trials_path, index=False)
        plots = self._save_plots(study)

        self.tracker.log_params({f"best_{k}": v for k, v in params.items()})
        self.tracker.log_metrics({"best_val_loss": best.value, "best_val_accuracy": result["best_val_accuracy"],
                                  "complete_trials": complete, "pruned_trials": pruned})
        self.tracker.log_artifacts(self.config.best_params_path, self.config.trials_path, *plots)

        logger.info(f"Best trial #{best.number}: val loss {best.value:.4f}, "
                    f"val acc {result['best_val_accuracy']:.4f} | {self._describe(params)}")
        logger.info(f"{complete} complete, {pruned} pruned. Saved {self.config.best_params_path}")
        return TuningArtifact(best_params_path=self.config.best_params_path, best_params=params,
                              best_val_loss=float(best.value), n_complete=complete, n_pruned=pruned)

    @staticmethod
    def _trainer_params(optuna_params: dict) -> dict:
        """Turn Optuna's flat parameter names back into ModelTrainerConfig fields."""
        p = dict(optuna_params)
        n_layers = p.pop("n_layers")
        params = {
            "hidden_layers": [p.pop(f"units_layer{i + 1}") for i in range(n_layers)],
            "activation": p.pop("activation"),
            "dropout": round(p.pop("dropout"), 4),
            "optimizer": p.pop("optimizer"),
            "weight_decay": float(f"{p.pop('weight_decay'):.3g}"),
            "batch_size": p.pop("batch_size"),
        }
        params["learning_rate"] = float(f"{p.pop('learning_rate_' + params['optimizer']):.3g}")
        if "momentum" in p:
            params["momentum"] = round(p.pop("momentum"), 4)
        return params

    def _save_plots(self, study) -> list:
        """Optimization history and parameter importance (matplotlib, so no extra dependency)."""
        paths = []
        try:
            import matplotlib.pyplot as plt
            from optuna.visualization import matplotlib as ovm

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")   # Optuna marks these plots as experimental
                for name, plot in (("optimization_history", ovm.plot_optimization_history),
                                   ("param_importances", ovm.plot_param_importances)):
                    try:
                        ax = plot(study)
                        fig = (ax[0] if isinstance(ax, np.ndarray) else ax).figure
                        fig.set_size_inches(9, 5)
                        fig.tight_layout()
                        path = self.config.root_dir / f"{name}.png"
                        fig.savefig(path, dpi=110)
                        plt.close(fig)
                        paths.append(path)
                    except Exception as e:   # e.g. importance needs >= 2 complete trials
                        logger.debug(f"Skipped {name} plot: {e!r}")
        except ImportError as e:
            logger.debug(f"Optuna plots unavailable: {e!r}")
        return paths

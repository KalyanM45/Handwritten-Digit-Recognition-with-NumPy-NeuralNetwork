"""
Stage 4 — Model training.

    for each epoch:
        shuffle the training data
        for each mini-batch:
            logits = model.forward(X)         # 1. forward pass
            loss   = loss_fn.forward(logits)  # 2. how wrong are we?
            model.backward(loss_fn.backward())# 3. backprop: gradients for every weight
            optimizer.step()                  # 4. update the weights
        evaluate on the validation set
        early stopping: keep the best weights, stop when validation loss stops improving
        callbacks: e.g. MLflow logging, Optuna pruning (return True to stop training)
"""

import time
from collections.abc import Callable

import numpy as np

from digit_recognizer.entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from digit_recognizer.entity.config_entity import ModelTrainerConfig
from digit_recognizer.exception import DigitRecognizerException, ModelBuildError, ModelTrainingError
from digit_recognizer.logger import get_logger
from digit_recognizer.nn import Sequential, SoftmaxCrossEntropy, build_optimizer
from digit_recognizer.utils.common import load_arrays, save_json
from digit_recognizer.utils.plots import plot_training_curves

logger = get_logger(__name__)

# Called after every epoch with (epoch, {"train_loss", "train_accuracy", "val_loss", "val_accuracy"}).
# Return True to stop training early (used by Optuna pruning); anything else continues.
EpochCallback = Callable[[int, dict], "bool | None"]


class EarlyStopping:
    """Remember the best weights; signal a stop after `patience` epochs without improvement."""

    def __init__(self, patience: int, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = np.inf
        self.best_epoch = 0
        self.best_weights = None
        self.epochs_without_improvement = 0

    def update(self, val_loss: float, epoch: int, model: Sequential) -> bool:
        """Return True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_weights = model.get_weights()
            self.epochs_without_improvement = 0
            return False
        self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig, transformation_artifact: DataTransformationArtifact | None = None,
                 callbacks: list[EpochCallback] | None = None) -> None:
        self.config = config
        self.transformation_artifact = transformation_artifact
        self.callbacks = list(callbacks or [])
        self.loss_fn = SoftmaxCrossEntropy()

    def initiate(self) -> ModelTrainerArtifact:
        """Pipeline stage: load the data, train, save the model, history and plot."""
        try:
            if self.transformation_artifact is None:
                raise ModelTrainingError("initiate() needs a DataTransformationArtifact")
            train = load_arrays(self.transformation_artifact.train_path)
            val = load_arrays(self.transformation_artifact.val_path)
            model, history = self.train(train["X"], train["y"], val["X"], val["y"])
            return self._finish(model, history)
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise ModelTrainingError("Unexpected error during training", e) from e

    def train(self, X_train, y_train, X_val, y_val, verbose: bool = True) -> tuple[Sequential, dict]:
        """
        Train in memory and return (model with the best weights restored, history).
        Saves nothing, so hyperparameter tuning can call it for every trial.
        """
        c = self.config
        model = self._build_model(X_train.shape[1])
        optimizer = build_optimizer(c.optimizer, model, c.learning_rate,
                                    momentum=c.momentum, weight_decay=c.weight_decay)
        if verbose:
            logger.info(f"Model:\n{model.summary()}")
            logger.info(f"Optimizer: {c.optimizer} (lr={c.learning_rate}, momentum={c.momentum}, "
                        f"weight_decay={c.weight_decay}), batch_size={c.batch_size}, max epochs={c.epochs}")

        history = self._fit(model, optimizer, X_train, y_train, X_val, y_val, verbose)
        if self.early_stopping.best_weights is None:
            raise ModelTrainingError("Training produced no usable weights")
        model.set_weights(self.early_stopping.best_weights)
        history["best_epoch"] = self.early_stopping.best_epoch
        return model, history

    # ------------------------------------------------------------------
    def _build_model(self, input_size: int) -> Sequential:
        c = self.config
        try:
            return Sequential.build_mlp(input_size, list(c.hidden_layers), c.num_classes,
                                        activation=c.activation, dropout=c.dropout, seed=c.seed)
        except ValueError as e:
            raise ModelBuildError("Could not build the network from these settings", e) from e

    def _fit(self, model, optimizer, X_train, y_train, X_val, y_val, verbose: bool = True) -> dict:
        c = self.config
        rng = np.random.default_rng(c.seed)
        self.early_stopping = EarlyStopping(c.early_stopping_patience)
        history = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}

        for epoch in range(1, c.epochs + 1):
            start = time.perf_counter()
            train_loss, train_acc = self._train_one_epoch(model, optimizer, X_train, y_train, rng)
            val_loss, val_acc = self.evaluate(model, X_val, y_val)

            for key, value in zip(history, (train_loss, train_acc, val_loss, val_acc), strict=True):
                history[key].append(value)

            stop = self.early_stopping.update(val_loss, epoch, model)
            marker = " *" if self.early_stopping.best_epoch == epoch else ""
            message = (f"epoch {epoch:3d}/{c.epochs} | train loss {train_loss:.4f} acc {train_acc:.4f} | "
                       f"val loss {val_loss:.4f} acc {val_acc:.4f} | {time.perf_counter() - start:.1f}s{marker}")
            logger.info(message) if verbose else logger.debug(message)

            metrics = {"train_loss": train_loss, "train_accuracy": train_acc,
                       "val_loss": val_loss, "val_accuracy": val_acc}
            results = [callback(epoch, metrics) for callback in self.callbacks]  # run every callback
            if any(r is True for r in results):
                logger.debug(f"A callback stopped training at epoch {epoch}")
                break
            if stop:
                logger.info(f"Early stopping: no improvement for {c.early_stopping_patience} epochs")
                break
        return history

    def _train_one_epoch(self, model, optimizer, X, y, rng) -> tuple[float, float]:
        model.train()
        order = rng.permutation(len(X))
        total_loss, correct = 0.0, 0

        for start in range(0, len(X), self.config.batch_size):
            batch = order[start:start + self.config.batch_size]
            X_batch, y_batch = X[batch], y[batch]

            logits = model.forward(X_batch)
            loss = self.loss_fn.forward(logits, y_batch)
            if not np.isfinite(loss):
                raise ModelTrainingError(
                    f"Loss became {loss} - training diverged. Try a lower learning_rate in config/settings.py."
                )
            model.backward(self.loss_fn.backward())
            optimizer.step()

            total_loss += loss * len(batch)
            correct += int((logits.argmax(axis=1) == y_batch).sum())

        # Note: these are averaged over the epoch while weights were changing, and with dropout on,
        # so they are a slightly pessimistic estimate of the final training performance.
        return total_loss / len(X), correct / len(X)

    def evaluate(self, model: Sequential, X: np.ndarray, y: np.ndarray, batch_size: int = 2048) -> tuple[float, float]:
        """Loss and accuracy with dropout off."""
        model.eval()
        total_loss, correct = 0.0, 0
        for start in range(0, len(X), batch_size):
            X_batch, y_batch = X[start:start + batch_size], y[start:start + batch_size]
            logits = model.forward(X_batch)
            total_loss += self.loss_fn.forward(logits, y_batch) * len(X_batch)
            correct += int((logits.argmax(axis=1) == y_batch).sum())
        model.train()
        return total_loss / len(X), correct / len(X)

    def _finish(self, model: Sequential, history: dict) -> ModelTrainerArtifact:
        c, es = self.config, self.early_stopping
        try:
            model.save(c.model_path)
        except OSError as e:
            raise ModelBuildError(f"Could not save the model to {c.model_path}", e) from e

        save_json(c.history_path, history)
        plot_training_curves(history, c.curves_plot_path, best_epoch=es.best_epoch)

        best_val_acc = history["val_accuracy"][es.best_epoch - 1]
        logger.info(f"Best epoch {es.best_epoch}: val loss {es.best_loss:.4f}, val acc {best_val_acc:.4f}")
        logger.info(f"Model saved to {c.model_path}")
        return ModelTrainerArtifact(
            model_path=c.model_path, history_path=c.history_path, best_epoch=es.best_epoch,
            best_val_loss=float(es.best_loss), best_val_accuracy=float(best_val_acc),
        )

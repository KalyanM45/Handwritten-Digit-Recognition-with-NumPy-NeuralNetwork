"""
Stage 5 — Model evaluation on the held-out test set (used only once, here).

Produces:
    metrics.json          accuracy, loss, per-digit precision/recall/F1, confusion matrix
    confusion_matrix.png  which digits get mixed up
    mistakes.png          examples the model got wrong
    reference.csv         monitoring features of the test set = the "normal" baseline
                          that production traffic is compared with (Evidently)
and decides whether the model is "accepted" (test accuracy >= min_test_accuracy).
"""

import numpy as np

from digit_recognizer.entity.artifact_entity import (
    DataTransformationArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from digit_recognizer.entity.config_entity import ModelEvaluationConfig
from digit_recognizer.exception import DigitRecognizerException, ModelEvaluationError
from digit_recognizer.logger import get_logger
from digit_recognizer.monitoring.features import monitoring_frame
from digit_recognizer.nn import Sequential, SoftmaxCrossEntropy
from digit_recognizer.utils.common import load_arrays, save_json
from digit_recognizer.utils.plots import plot_confusion_matrix, plot_mistakes

logger = get_logger(__name__)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """cm[i, j] = number of images of digit i predicted as digit j."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_metrics(cm: np.ndarray) -> dict[str, dict[str, float]]:
    tp = np.diag(cm).astype(float)
    predicted = cm.sum(axis=0)   # column sums: how often each digit was predicted
    actual = cm.sum(axis=1)      # row sums: how often each digit really appears
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {
        str(i): {"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4),
                 "f1": round(float(f1[i]), 4), "support": int(actual[i])}
        for i in range(len(tp))
    }


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig, transformation_artifact: DataTransformationArtifact,
                 trainer_artifact: ModelTrainerArtifact) -> None:
        self.config = config
        self.transformation_artifact = transformation_artifact
        self.trainer_artifact = trainer_artifact

    def initiate(self) -> ModelEvaluationArtifact:
        try:
            c = self.config
            test = load_arrays(self.transformation_artifact.test_path)
            X_test, y_test = test["X"], test["y"]

            model = Sequential.load(self.trainer_artifact.model_path)
            probs = model.predict_proba(X_test)
            y_pred = probs.argmax(axis=1)

            num_classes = probs.shape[1]
            test_loss = float(-np.mean(np.log(probs[np.arange(len(y_test)), y_test] + SoftmaxCrossEntropy.EPS)))
            accuracy = float((y_pred == y_test).mean())
            cm = confusion_matrix(y_test, y_pred, num_classes)
            per_class = per_class_metrics(cm)
            is_accepted = accuracy >= c.min_test_accuracy

            save_json(c.metrics_path, {
                "test_accuracy": round(accuracy, 4),
                "test_loss": round(test_loss, 4),
                "min_test_accuracy": c.min_test_accuracy,
                "is_accepted": is_accepted,
                "best_epoch": self.trainer_artifact.best_epoch,
                "per_class": per_class,
                "confusion_matrix": cm.tolist(),
            })
            plot_confusion_matrix(cm, c.confusion_matrix_plot_path)
            plot_mistakes(X_test, y_test, y_pred, c.mistakes_plot_path)

            reference = monitoring_frame(X_test * 255.0, probs)   # back to raw pixels, as the API sees them
            reference["true_label"] = y_test
            reference.to_csv(c.reference_path, index=False)

            self._log_summary(accuracy, test_loss, cm, per_class, is_accepted)
            return ModelEvaluationArtifact(metrics_path=c.metrics_path, test_accuracy=accuracy,
                                           test_loss=test_loss, is_accepted=is_accepted)
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise ModelEvaluationError("Unexpected error during model evaluation", e) from e

    def _log_summary(self, accuracy, test_loss, cm, per_class, is_accepted) -> None:
        logger.info(f"Test accuracy: {accuracy:.4f} | test loss: {test_loss:.4f}")
        worst = min(per_class, key=lambda d: per_class[d]["f1"])
        logger.info(f"Hardest digit: {worst} (F1 {per_class[worst]['f1']:.4f})")

        off_diag = cm.copy()
        np.fill_diagonal(off_diag, 0)
        true_digit, pred_digit = np.unravel_index(off_diag.argmax(), off_diag.shape)
        logger.info(f"Most common mistake: {true_digit} predicted as {pred_digit} "
                    f"({off_diag[true_digit, pred_digit]} times)")

        if is_accepted:
            logger.info(f"Model ACCEPTED (>= {self.config.min_test_accuracy})")
        else:
            logger.warning(f"Model NOT accepted: {accuracy:.4f} < {self.config.min_test_accuracy}")

"""Plots saved as PNG files (no window needed)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def _save(fig, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_training_curves(history: dict, path: Path, best_epoch: int | None = None) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in ((ax1, "loss", "cross-entropy"), (ax2, "accuracy", "accuracy")):
        ax.plot(epochs, history[f"train_{metric}"], label="train")
        ax.plot(epochs, history[f"val_{metric}"], label="validation")
        if best_epoch:
            ax.axvline(best_epoch, color="gray", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch})")
        ax.set(title=metric.capitalize(), xlabel="epoch", ylabel=label)
        ax.legend()
    _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    n = cm.shape[0]
    ax.set(xticks=range(n), yticks=range(n), xlabel="predicted digit", ylabel="true digit",
           title="Confusion matrix (test set)")
    threshold = cm.max() / 2
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > threshold else "black")
    _save(fig, path)


def plot_mistakes(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, path: Path, count: int = 18) -> None:
    wrong = np.flatnonzero(y_true != y_pred)[:count]
    cols = 6
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 1.9 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, wrong, strict=False):   # fewer mistakes than panels is fine
        ax.imshow(X[i].reshape(28, 28), cmap="gray")
        ax.set_title(f"true {y_true[i]} / pred {y_pred[i]}", fontsize=9)
    fig.suptitle("Misclassified test digits")
    _save(fig, path)

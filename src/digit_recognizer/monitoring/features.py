"""
Monitoring features: a few numbers that describe each input image and prediction.

Drift detection on 784 raw pixels is noisy and hard to interpret, so (as is
usual for image models) we monitor a small set of summary features instead.
They are computed the same way for:
    the reference data   the test set, at evaluation time (reference.csv)
    the current data     live production requests (prediction log)
and Evidently compares the two distributions.
"""

import numpy as np
import pandas as pd

from digit_recognizer.constants import IMAGE_SIZE

# Columns Evidently checks for drift
NUMERIC_FEATURES = ["mean_intensity", "ink_fraction", "bbox_height", "bbox_width",
                    "center_row", "center_col", "confidence", "margin"]
CATEGORICAL_FEATURES = ["predicted"]
MONITORED_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def image_features(pixels: np.ndarray) -> pd.DataFrame:
    """pixels: (N, 784) or (N, 28, 28) raw values 0..255 -> one row of features per image."""
    imgs = np.asarray(pixels, dtype=np.float32).reshape(-1, IMAGE_SIZE, IMAGE_SIZE) / 255.0
    ink = imgs > 0.2
    rows_any, cols_any = ink.any(axis=2), ink.any(axis=1)

    def extent(mask: np.ndarray) -> np.ndarray:
        first = mask.argmax(axis=1)
        last = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)
        return np.where(mask.any(axis=1), last - first + 1, 0)

    total = imgs.sum(axis=(1, 2))
    grid = np.arange(IMAGE_SIZE, dtype=np.float32)
    safe_total = np.where(total > 0, total, 1.0)
    return pd.DataFrame({
        "mean_intensity": imgs.mean(axis=(1, 2)),
        "ink_fraction": ink.mean(axis=(1, 2)),
        "bbox_height": extent(rows_any),
        "bbox_width": extent(cols_any),
        "center_row": (imgs.sum(axis=2) * grid).sum(axis=1) / safe_total,
        "center_col": (imgs.sum(axis=1) * grid).sum(axis=1) / safe_total,
    })


def prediction_features(probs: np.ndarray) -> pd.DataFrame:
    """probs: (N, 10) softmax outputs -> predicted digit, confidence, margin over the runner-up."""
    probs = np.asarray(probs, dtype=np.float64)
    top2 = np.sort(probs, axis=1)[:, -2:]
    return pd.DataFrame({
        "predicted": probs.argmax(axis=1).astype(int),
        "confidence": top2[:, 1],
        "margin": top2[:, 1] - top2[:, 0],
    })


def monitoring_frame(pixels: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    return pd.concat([image_features(pixels), prediction_features(probs)], axis=1)[MONITORED_COLUMNS]

"""
Stage 3 — Data transformation: turn raw files into model-ready arrays.

    - flatten each 28x28 image into a 784-long vector
    - scale pixels from 0..255 to 0..1  (see `preprocess_images`, also used at prediction time)
    - split the training set into train / validation (stratified, so every
      digit is equally represented in both)
    - save train.npz, val.npz, test.npz
"""

import numpy as np

from digit_recognizer.constants import NUM_PIXELS
from digit_recognizer.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from digit_recognizer.entity.config_entity import DataTransformationConfig
from digit_recognizer.exception import DataTransformationError, DigitRecognizerException
from digit_recognizer.logger import get_logger
from digit_recognizer.utils.common import save_arrays
from digit_recognizer.utils.idx import read_idx

logger = get_logger(__name__)

PIXEL_MAX = 255.0


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """
    The single source of truth for preprocessing. Training and prediction both
    call this, so the model always sees inputs prepared the same way.

    Input: (N, 28, 28) or (N, 784) with values 0..255  ->  Output: (N, 784) float32 in 0..1
    """
    images = np.asarray(images)
    return images.reshape(images.shape[0], NUM_PIXELS).astype(np.float32) / PIXEL_MAX


class DataTransformation:
    def __init__(self, config: DataTransformationConfig, ingestion_artifact: DataIngestionArtifact,
                 validation_artifact: DataValidationArtifact) -> None:
        self.config = config
        self.ingestion_artifact = ingestion_artifact
        self.validation_artifact = validation_artifact

    def initiate(self) -> DataTransformationArtifact:
        try:
            if not self.validation_artifact.is_valid:
                raise DataTransformationError("Refusing to transform data that failed validation")

            a, c = self.ingestion_artifact, self.config
            X_train_full = preprocess_images(read_idx(a.train_images_path)[1])
            y_train_full = read_idx(a.train_labels_path)[1].astype(np.int64)
            X_test = preprocess_images(read_idx(a.test_images_path)[1])
            y_test = read_idx(a.test_labels_path)[1].astype(np.int64)

            train_idx, val_idx = self._stratified_split(y_train_full, c.val_size, c.seed)
            X_train, y_train = X_train_full[train_idx], y_train_full[train_idx]
            X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

            save_arrays(c.train_path, X=X_train, y=y_train)
            save_arrays(c.val_path, X=X_val, y=y_val)
            save_arrays(c.test_path, X=X_test, y=y_test)

            logger.info(f"Split sizes - train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}")
            logger.debug(f"Pixel range after scaling: [{X_train.min():.2f}, {X_train.max():.2f}]")
            return DataTransformationArtifact(
                train_path=c.train_path, val_path=c.val_path, test_path=c.test_path,
                num_features=X_train.shape[1],
            )
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise DataTransformationError("Unexpected error during data transformation", e) from e

    @staticmethod
    def _stratified_split(y: np.ndarray, val_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Pick `val_size` indices so each class keeps its share; the rest is training data."""
        if not 0 < val_size < len(y):
            raise DataTransformationError(f"val_size must be between 1 and {len(y) - 1}, got {val_size}")
        rng = np.random.default_rng(seed)
        val_fraction = val_size / len(y)
        val_parts = []
        for cls in np.unique(y):
            cls_idx = rng.permutation(np.flatnonzero(y == cls))
            val_parts.append(cls_idx[:round(len(cls_idx) * val_fraction)])
        val_idx = np.concatenate(val_parts)
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[val_idx] = False
        return rng.permutation(np.flatnonzero(train_mask)), rng.permutation(val_idx)

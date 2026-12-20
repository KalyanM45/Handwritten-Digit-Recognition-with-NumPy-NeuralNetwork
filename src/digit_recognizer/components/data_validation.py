"""
Stage 2 — Data validation: make sure the raw files really look like MNIST
before spending time training on them.

Checks per split (train/test):
    - file headers have the right magic numbers
    - image and label counts match each other and the expected size
    - images are 28 x 28
    - labels are in 0..9 and every class appears

Writes a JSON report and raises DataValidationError if any check fails.
"""

import numpy as np

from digit_recognizer.entity.artifact_entity import DataIngestionArtifact, DataValidationArtifact
from digit_recognizer.entity.config_entity import DataValidationConfig
from digit_recognizer.exception import DataValidationError, DigitRecognizerException
from digit_recognizer.logger import get_logger
from digit_recognizer.utils.common import save_json
from digit_recognizer.utils.idx import IMAGES_MAGIC, LABELS_MAGIC, read_idx

logger = get_logger(__name__)


class DataValidation:
    def __init__(self, config: DataValidationConfig, ingestion_artifact: DataIngestionArtifact) -> None:
        self.config = config
        self.ingestion_artifact = ingestion_artifact

    def initiate(self) -> DataValidationArtifact:
        try:
            a, c = self.ingestion_artifact, self.config
            report = {
                "train": self._validate_split(a.train_images_path, a.train_labels_path, c.expected_train_count),
                "test": self._validate_split(a.test_images_path, a.test_labels_path, c.expected_test_count),
            }
            is_valid = all(split["is_valid"] for split in report.values())
            save_json(c.report_path, {"is_valid": is_valid, "splits": report})

            for split, result in report.items():
                failed = [name for name, ok in result["checks"].items() if not ok]
                if failed:
                    logger.error(f"{split}: failed checks {failed}")
                else:
                    logger.info(f"{split}: all {len(result['checks'])} checks passed")

            if not is_valid:
                raise DataValidationError(f"Data validation failed, see {c.report_path}")
            return DataValidationArtifact(is_valid=True, report_path=c.report_path)
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise DataValidationError("Unexpected error during data validation", e) from e

    def _validate_split(self, images_path, labels_path, expected_count: int) -> dict:
        c = self.config
        images_magic, images = read_idx(images_path)
        labels_magic, labels = read_idx(labels_path)
        counts = np.bincount(labels.astype(np.int64), minlength=c.num_classes)

        checks = {
            "images_magic_number": images_magic == IMAGES_MAGIC,
            "labels_magic_number": labels_magic == LABELS_MAGIC,
            "image_count_matches_labels": images.shape[0] == labels.shape[0],
            "expected_count": images.shape[0] == expected_count,
            "image_shape": images.shape[1:] == (c.image_height, c.image_width),
            "labels_in_range": int(labels.max()) < c.num_classes,
            "all_classes_present": bool((counts[:c.num_classes] > 0).all()),
        }
        return {
            "is_valid": all(checks.values()),
            "checks": {k: bool(v) for k, v in checks.items()},
            "num_images": int(images.shape[0]),
            "image_shape": list(images.shape[1:]),
            "class_counts": {str(i): int(n) for i, n in enumerate(counts)},
        }

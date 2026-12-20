"""
Stage 1 — Data ingestion: download the four raw MNIST files.

- Skips files that are already downloaded and readable.
- Tries each mirror in order until one works.
- Downloads to a temporary file and renames it only when complete, so a
  failed download never leaves a half-written file behind.
"""

import gzip
import urllib.error
import urllib.request
from pathlib import Path

from digit_recognizer.entity.artifact_entity import DataIngestionArtifact
from digit_recognizer.entity.config_entity import DataIngestionConfig
from digit_recognizer.exception import DataIngestionError, DigitRecognizerException
from digit_recognizer.logger import get_logger

logger = get_logger(__name__)

REQUIRED_KEYS = ("train_images", "train_labels", "test_images", "test_labels")


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def initiate(self) -> DataIngestionArtifact:
        try:
            missing = [k for k in REQUIRED_KEYS if k not in self.config.files]
            if missing:
                raise DataIngestionError(f"settings.py (DataSettings.files) is missing entries: {missing}")

            paths = {key: self._ensure_file(self.config.files[key]) for key in REQUIRED_KEYS}
            artifact = DataIngestionArtifact(
                train_images_path=paths["train_images"],
                train_labels_path=paths["train_labels"],
                test_images_path=paths["test_images"],
                test_labels_path=paths["test_labels"],
            )
            logger.info(f"Data ingestion complete: files in {self.config.root_dir}")
            return artifact
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise DataIngestionError("Unexpected error during data ingestion", e) from e

    # ------------------------------------------------------------------
    def _ensure_file(self, file_name: str) -> Path:
        path = self.config.root_dir / file_name
        if path.exists() and self._is_readable_gzip(path):
            logger.info(f"Already downloaded: {file_name}")
            return path
        if path.exists():
            logger.warning(f"Existing file is corrupt, downloading again: {file_name}")
            path.unlink()

        errors = []
        for mirror in self.config.mirrors:
            url = mirror.rstrip("/") + "/" + file_name
            try:
                self._download(url, path)
                return path
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                logger.warning(f"Download failed from {url}: {e}")
                errors.append(f"{url}: {e}")

        raise DataIngestionError(f"Could not download {file_name} from any mirror: {errors}")

    def _download(self, url: str, path: Path) -> None:
        logger.info(f"Downloading {url}")
        tmp_path = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=self.config.timeout_seconds) as response:
                tmp_path.write_bytes(response.read())
            if not self._is_readable_gzip(tmp_path):
                raise ValueError("downloaded file is not a valid gzip archive")
            tmp_path.replace(path)
            logger.info(f"Saved {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    @staticmethod
    def _is_readable_gzip(path: Path) -> bool:
        try:
            with gzip.open(path, "rb") as f:
                f.read(16)
            return path.stat().st_size > 0
        except (OSError, EOFError):
            return False

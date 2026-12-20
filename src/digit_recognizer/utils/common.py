"""Small helpers shared by all components."""

import json
from pathlib import Path
from typing import Any

import numpy as np

from digit_recognizer.logger import get_logger

logger = get_logger(__name__)


def create_directories(*paths: Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    logger.debug(f"Saved JSON: {path}")


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_arrays(path: Path, **arrays: np.ndarray) -> None:
    """Save named NumPy arrays to one compressed .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    logger.debug(f"Saved arrays {list(arrays)} to {path}")


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def file_hash(*paths: Path, length: int = 12) -> str:
    """Short SHA-256 over one or more files: identifies a dataset or model version."""
    import hashlib

    digest = hashlib.sha256()
    for path in paths:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()[:length]

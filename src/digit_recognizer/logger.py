"""
Project-wide logging.

- Console: INFO and above, so the terminal stays readable.
- File (logs/digit_recognizer.log): DEBUG and above, rotated at 5 MB, last 5 files kept.

Usage in any module:

    from digit_recognizer.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Something happened")
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from digit_recognizer.constants import LOG_FILE_NAME, LOGS_DIR

ROOT_LOGGER_NAME = "digit_recognizer"
LOG_FORMAT = "[%(asctime)s] %(levelname)-8s %(name)s:%(lineno)d - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _configure_root_logger() -> logging.Logger:
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if root.handlers:  # already configured
        return root

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)

    file_handler = RotatingFileHandler(
        LOGS_DIR / LOG_FILE_NAME, maxBytes=5_000_000, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    root.propagate = False  # don't duplicate messages through Python's root logger
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a logger that is a child of the project logger."""
    _configure_root_logger()
    if not name.startswith(ROOT_LOGGER_NAME):
        name = f"{ROOT_LOGGER_NAME}.{name}"
    return logging.getLogger(name)

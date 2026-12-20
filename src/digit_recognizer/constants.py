"""Fixed values used across the project. Everything you may want to change is in config/settings.py."""

from pathlib import Path

from digit_recognizer.config.settings import SETTINGS

# src/digit_recognizer/constants.py -> parents[2] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

LOGS_DIR = PROJECT_ROOT / SETTINGS.paths.logs_dir
LOG_FILE_NAME = "digit_recognizer.log"

IMAGE_SIZE = 28
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE
NUM_CLASSES = 10

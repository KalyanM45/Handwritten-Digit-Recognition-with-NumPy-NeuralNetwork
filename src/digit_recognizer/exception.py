"""
Custom exceptions.

Every error raised by this project is a subclass of DigitRecognizerException, so callers
(the CLI today, an API later) can catch one type and still know which stage
failed. When a low-level error (FileNotFoundError, KeyError, ...) is wrapped,
the exception keeps the original error and the file and line where it happened.

Pattern used inside every component:

    try:
        ...
    except DigitRecognizerException:
        raise                       # already ours: pass it on unchanged
    except Exception as e:
        raise DataIngestionError("Could not download MNIST", e) from e
"""

from pathlib import Path


class DigitRecognizerException(Exception):
    """Base class for all project errors."""

    def __init__(self, message: str, error: BaseException | None = None):
        self.message = message
        self.original_error = error
        self.file_name, self.line_number = self._locate(error)
        super().__init__(str(self))

    @staticmethod
    def _locate(error: BaseException | None) -> tuple[str | None, int | None]:
        """Return the file and line where the original error was raised."""
        tb = error.__traceback__ if error is not None else None
        if tb is None:
            return None, None
        while tb.tb_next is not None:  # walk down to the deepest frame
            tb = tb.tb_next
        return tb.tb_frame.f_code.co_filename, tb.tb_lineno

    def __str__(self) -> str:
        text = f"[{type(self).__name__}] {self.message}"
        if self.original_error is not None:
            text += f" | caused by {type(self.original_error).__name__}: {self.original_error}"
        if self.file_name is not None:
            text += f" | at {Path(self.file_name).name}:{self.line_number}"
        return text


class ConfigurationError(DigitRecognizerException):
    """A config or params file is missing or malformed."""


class DataIngestionError(DigitRecognizerException):
    """Downloading the raw dataset failed."""


class DataValidationError(DigitRecognizerException):
    """The raw data does not look like MNIST should."""


class DataTransformationError(DigitRecognizerException):
    """Parsing, scaling or splitting the data failed."""


class ModelBuildError(DigitRecognizerException):
    """The network could not be built, saved or loaded."""


class ModelTrainingError(DigitRecognizerException):
    """Training failed, e.g. the loss became NaN."""


class ModelEvaluationError(DigitRecognizerException):
    """Computing test metrics failed."""


class ModelNotFoundError(DigitRecognizerException):
    """Prediction was requested but no trained model exists yet."""


class PredictionError(DigitRecognizerException):
    """The input for prediction is invalid or inference failed."""


class HyperparameterTuningError(DigitRecognizerException):
    """The hyperparameter search could not run or produced no usable trial."""


class PredictionStoreError(DigitRecognizerException):
    """Reading or writing the production prediction log failed."""


class MonitoringError(DigitRecognizerException):
    """Building the production monitoring report failed."""

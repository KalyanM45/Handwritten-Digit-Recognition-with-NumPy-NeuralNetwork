"""
Prediction pipeline: load the trained model once, then predict many times.

The FastAPI service (api/app.py) wraps this class.

    predictor = DigitPredictor()
    predictor.predict(array_28x28)          -> [{"digit": 7, "confidence": 0.99, ...}]
    predictor.predict_image("my_digit.png") -> {"digit": 7, "confidence": 0.99, ...}
"""

from pathlib import Path

import numpy as np

from digit_recognizer.components.data_transformation import preprocess_images
from digit_recognizer.config.configuration import ConfigurationManager
from digit_recognizer.constants import IMAGE_SIZE, NUM_PIXELS
from digit_recognizer.exception import DigitRecognizerException, ModelBuildError, ModelNotFoundError, PredictionError
from digit_recognizer.logger import get_logger
from digit_recognizer.nn import Sequential
from digit_recognizer.utils.common import file_hash
from digit_recognizer.utils.image import load_image_as_mnist

logger = get_logger(__name__)


class DigitPredictor:
    def __init__(self, model_path: Path | None = None, model_version: str | None = None) -> None:
        if model_path is None:
            model_path = ConfigurationManager().get_serving_config().model_path
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise ModelNotFoundError(
                f"No trained model at {self.model_path}. Run `python main.py train` first."
            )
        try:
            self.model = Sequential.load(self.model_path)
        except Exception as e:
            raise ModelBuildError(f"Could not load model from {self.model_path}", e) from e
        if self.model.input_size != NUM_PIXELS:
            raise ModelBuildError(f"Model expects {self.model.input_size} inputs, not {NUM_PIXELS}")
        # Identifies which model made each production prediction (registry version or file hash)
        self.model_version = model_version or f"local-{file_hash(self.model_path)}"
        logger.info(f"Loaded model {self.model_version} from {self.model_path} "
                    f"({self.model.num_parameters:,} parameters)")

    # ------------------------------------------------------------------
    def predict(self, images) -> list[dict]:
        """
        images: raw pixel values 0..255 in any of these shapes:
            (28, 28) or (784,)        one image
            (N, 28, 28) or (N, 784)   a batch
        """
        return self.predict_detailed(images)[2]

    def predict_detailed(self, images) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        """Like predict(), but also returns the validated pixels (N, 784) and raw probabilities (N, 10)."""
        try:
            batch = self._validate(images)
            probs = self.model.predict_proba(preprocess_images(batch))
            results = [self._format(p) for p in probs]
            logger.debug(f"Predicted {len(results)} image(s): {[r['digit'] for r in results]}")
            return batch, probs, results
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise PredictionError("Prediction failed", e) from e

    def predict_image(self, path: Path) -> dict:
        """Predict from an image file (PNG, JPG, ...) of a single handwritten digit."""
        path = Path(path)
        if not path.is_file():
            raise PredictionError(f"Image not found: {path}")
        try:
            pixels = load_image_as_mnist(path)
        except Exception as e:
            raise PredictionError(f"Could not read image {path}", e) from e
        result = self.predict(pixels)[0]
        logger.info(f"{path.name}: predicted {result['digit']} ({result['confidence']:.1%})")
        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _validate(images) -> np.ndarray:
        try:
            arr = np.asarray(images, dtype=np.float32)
        except (TypeError, ValueError) as e:
            raise PredictionError("Input must be numeric pixel values", e) from e

        if arr.shape in ((IMAGE_SIZE, IMAGE_SIZE), (NUM_PIXELS,)):
            arr = arr.reshape(1, NUM_PIXELS)          # single image -> batch of 1
        elif arr.ndim == 3 and arr.shape[1:] == (IMAGE_SIZE, IMAGE_SIZE):
            arr = arr.reshape(len(arr), NUM_PIXELS)
        elif not (arr.ndim == 2 and arr.shape[1] == NUM_PIXELS):
            raise PredictionError(
                f"Expected shape (28, 28), (784,), (N, 28, 28) or (N, 784); got {arr.shape}"
            )
        if arr.shape[0] == 0:
            raise PredictionError("Input contains no images")
        if not np.isfinite(arr).all():
            raise PredictionError("Input contains NaN or infinite values")
        if arr.min() < 0 or arr.max() > 255:
            raise PredictionError(
                f"Pixel values must be in 0..255, got [{arr.min():.2f}, {arr.max():.2f}]"
            )
        return arr

    @staticmethod
    def _format(probs: np.ndarray) -> dict:
        digit = int(probs.argmax())
        return {
            "digit": digit,
            "confidence": round(float(probs[digit]), 4),
            "probabilities": {str(d): round(float(p), 4) for d, p in enumerate(probs)},
        }

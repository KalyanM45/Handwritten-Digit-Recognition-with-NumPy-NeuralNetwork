import numpy as np
import pytest
from PIL import Image, ImageDraw

from digit_recognizer.exception import ModelNotFoundError, PredictionError
from digit_recognizer.pipeline.prediction_pipeline import DigitPredictor
from digit_recognizer.utils.image import load_image_as_mnist


@pytest.fixture
def predictor(saved_model_path) -> DigitPredictor:
    return DigitPredictor(model_path=saved_model_path)


def test_missing_model_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        DigitPredictor(model_path=tmp_path / "nope.npz")


@pytest.mark.parametrize("shape, expected", [
    ((28, 28), 1), ((784,), 1), ((3, 28, 28), 3), ((4, 784), 4),
])
def test_accepts_supported_shapes(predictor, shape, expected):
    results = predictor.predict(np.full(shape, 128))
    assert len(results) == expected
    r = results[0]
    assert 0 <= r["digit"] <= 9
    assert abs(sum(r["probabilities"].values()) - 1.0) < 1e-3


@pytest.mark.parametrize("bad_input", [
    np.zeros((10, 10)),            # wrong shape
    np.full((28, 28), 300),        # out of range
    np.full((28, 28), -1),         # negative
    np.full((28, 28), np.nan),     # NaN
    np.zeros((0, 784)),            # empty batch
    [["a"] * 28] * 28,             # not numbers
])
def test_rejects_invalid_input(predictor, bad_input):
    with pytest.raises(PredictionError):
        predictor.predict(bad_input)


def test_missing_image_file(predictor, tmp_path):
    with pytest.raises(PredictionError):
        predictor.predict_image(tmp_path / "missing.png")


def test_image_is_converted_to_mnist_style(tmp_path):
    # A dark "1" drawn on a large white background, like a photo of paper
    img = Image.new("RGB", (200, 300), "white")
    ImageDraw.Draw(img).line([(100, 40), (100, 260)], fill="black", width=20)
    path = tmp_path / "one.png"
    img.save(path)

    arr = load_image_as_mnist(path)
    assert arr.shape == (28, 28)
    assert arr[0, 0] == 0                 # background became black
    assert arr.max() > 200                # digit became bright
    rows = np.flatnonzero(arr.max(axis=1) > 0)
    assert rows[-1] - rows[0] + 1 <= 21   # digit fits the 20-pixel box

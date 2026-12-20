"""
Wraps the NumPy network as an MLflow "pyfunc" model.

MLflow does not know our home-made network, so we give it a small adapter.
Anything that understands MLflow models (mlflow models serve, Databricks,
SageMaker, ...) can then load and call it:

    model = mlflow.pyfunc.load_model("models:/digit-recognizer-ann@champion")
    model.predict(pixels)      # numpy array (N, 784) of raw 0..255 pixels
"""

from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd


class DigitRecognizerPyfunc(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        from digit_recognizer.pipeline.prediction_pipeline import DigitPredictor

        self.predictor = DigitPredictor(context.artifacts["model"])

    def predict(self, context, model_input, params=None) -> pd.DataFrame:
        pixels = np.asarray(model_input, dtype=np.float32)
        results = self.predictor.predict(pixels)
        return pd.DataFrame({"digit": [r["digit"] for r in results],
                             "confidence": [r["confidence"] for r in results]})


def log_pyfunc_model(mlflow, model_path: Path):
    """Log model.npz inside an MLflow pyfunc model named 'model'; returns ModelInfo."""
    example = np.zeros((1, 784), dtype=np.float32)   # tensor schema: (-1, 784) float32
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=DigitRecognizerPyfunc(),
        artifacts={"model": str(model_path)},
        input_example=example,
    )

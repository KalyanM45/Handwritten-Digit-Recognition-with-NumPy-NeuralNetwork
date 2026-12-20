"""Request and response models for the API (validated by FastAPI / pydantic)."""

from pydantic import BaseModel, Field


class PixelsRequest(BaseModel):
    images: list = Field(
        ...,
        description="Raw pixel values 0..255. One image as 28x28 or 784 numbers, "
                    "or a batch as N x 28 x 28 or N x 784. White digit on black background (MNIST style).",
    )


class Prediction(BaseModel):
    prediction_id: str | None = Field(None, description="Use this id to send feedback with the true digit")
    digit: int
    confidence: float
    probabilities: dict[str, float]


class PredictionResponse(BaseModel):
    model_version: str
    predictions: list[Prediction]


class FeedbackRequest(BaseModel):
    prediction_id: str
    true_label: int = Field(..., ge=0, le=9, description="The digit the image really shows")


class FeedbackResponse(BaseModel):
    prediction_id: str
    predicted: int
    true_label: int
    correct: bool


class HealthResponse(BaseModel):
    status: str
    model_version: str
    prediction_log: bool

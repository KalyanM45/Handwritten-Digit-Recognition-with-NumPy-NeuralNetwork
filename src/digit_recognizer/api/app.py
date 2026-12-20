"""
REST API for the digit recognizer (FastAPI).

    GET  /                       web page: draw or upload a digit, see the prediction, give feedback
    GET  /health                 is the service up, which model is loaded
    GET  /model                  model details (architecture, parameters, version)
    POST /predict                JSON pixels -> digits          (logged)
    POST /predict/image          image upload -> digit          (logged)
    POST /feedback               the true digit for an earlier prediction
    GET  /monitoring/summary     live statistics: volume, confidence, accuracy on feedback
    GET  /monitoring/daily       the same per day

Run:   python main.py serve      then open http://localhost:8000  (API docs: /docs)

Production logging, on three levels:
    1. request log     every HTTP request: id, method, path, status, latency (logs/ file)
    2. prediction log  every prediction with its features in production/predictions.db,
                       plus readable daily CSVs in production/metrics/
    3. feedback        true labels joined to predictions, so live accuracy can be measured
`python main.py monitor` turns 2 and 3 into a drift and performance report (Evidently).
"""

import io
import json
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from PIL import Image, UnidentifiedImageError

from digit_recognizer.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    PixelsRequest,
    PredictionResponse,
)
from digit_recognizer.config.configuration import ConfigurationManager
from digit_recognizer.exception import DigitRecognizerException, ModelNotFoundError, PredictionError
from digit_recognizer.logger import get_logger
from digit_recognizer.monitoring.csv_log import CsvMetricsLog
from digit_recognizer.monitoring.features import monitoring_frame
from digit_recognizer.monitoring.prediction_store import PredictionStore
from digit_recognizer.pipeline.prediction_pipeline import DigitPredictor
from digit_recognizer.utils.image import to_mnist_format

logger = get_logger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


def load_predictor(cm: ConfigurationManager) -> DigitPredictor:
    """Local model file, or the champion from the MLflow Model Registry (ServingSettings.model_source)."""
    serving = cm.get_serving_config()
    if serving.settings.model_source == "mlflow":
        from digit_recognizer.tracking import ExperimentTracker

        try:
            model_path, version = ExperimentTracker(cm.get_mlflow_config()).download_champion(
                cm.project_root / cm.settings.paths.artifacts_dir / "serving_model")
        except Exception as e:
            raise ModelNotFoundError("Could not load the champion model from the MLflow registry", e) from e
        return DigitPredictor(model_path, model_version=version)
    return DigitPredictor(serving.model_path)


def create_app(predictor: DigitPredictor | None = None, store: PredictionStore | None = None,
               config_manager: ConfigurationManager | None = None,
               metrics_log: CsvMetricsLog | None = None) -> FastAPI:
    cm = config_manager or ConfigurationManager()
    settings = cm.settings.serving
    low_confidence = cm.settings.monitoring.low_confidence

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.predictor = predictor or load_predictor(cm)
        serving_config = cm.get_serving_config()
        app.state.store = store or PredictionStore(serving_config.prediction_db_path)
        app.state.metrics_log = metrics_log or CsvMetricsLog(serving_config.metrics_dir)
        logger.info(f"API ready: model {app.state.predictor.model_version}, "
                    f"prediction log {app.state.store.db_path}, metrics in {app.state.metrics_log.root_dir}")
        yield
        logger.info("API shutting down")

    app = FastAPI(title="Digit Recognizer ANN", version="1.0.0", lifespan=lifespan,
                  description="Handwritten digit recognition with a NumPy MLP. Every prediction is logged; "
                              "send the true digit to /feedback so production accuracy can be measured.")

    # ----- request logging ----------------------------------------------
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(f"[{request_id}] {request.method} {request.url.path} crashed")
            raise
        elapsed = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(f"[{request_id}] {request.method} {request.url.path} -> {response.status_code} "
                    f"({elapsed:.1f} ms)")
        return response

    @app.exception_handler(PredictionError)
    async def prediction_error(_request: Request, exc: PredictionError):
        return JSONResponse(status_code=422, content={"detail": exc.message})

    @app.exception_handler(DigitRecognizerException)
    async def internal_error(_request: Request, exc: DigitRecognizerException):
        logger.error(str(exc))
        return JSONResponse(status_code=500, content={"detail": "Internal error, see the server logs"})

    # ----- helpers ---------------------------------------------------------
    def _predict_and_log(request: Request, images, source: str) -> PredictionResponse:
        predictor: DigitPredictor = request.app.state.predictor
        start = time.perf_counter()
        if len(DigitPredictor._validate(images)) > settings.max_batch_size:
            raise HTTPException(413, f"At most {settings.max_batch_size} images per request")
        pixels, probs, results = predictor.predict_detailed(images)
        latency_ms = (time.perf_counter() - start) * 1000

        ids = [None] * len(results)
        try:
            ids = request.app.state.store.log_predictions(
                features=monitoring_frame(pixels, probs), probs=probs,
                pixels=pixels if settings.store_inputs else None,
                model_version=predictor.model_version, source=source, latency_ms=latency_ms)
            request.app.state.metrics_log.log_predictions(ids, results, predictor.model_version, source,
                                                          latency_ms)
        except DigitRecognizerException as e:
            # Never fail the user's request because logging failed - but make it loud
            logger.error(f"Prediction served but NOT (fully) logged: {e}")

        logger.info(f"{source}: {len(results)} image(s) -> {[r['digit'] for r in results]} "
                    f"({latency_ms:.1f} ms, model {predictor.model_version})")
        predictions = [{"prediction_id": pid, **r} for pid, r in zip(ids, results, strict=True)]
        return PredictionResponse(model_version=predictor.model_version, predictions=predictions)

    # ----- endpoints -------------------------------------------------------
    @app.get("/", include_in_schema=False)
    def web_page():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request):
        return HealthResponse(status="ok", model_version=request.app.state.predictor.model_version,
                              prediction_log=request.app.state.store is not None)

    @app.get("/model")
    def model_info(request: Request):
        p: DigitPredictor = request.app.state.predictor
        return {"model_version": p.model_version, "parameters": p.model.num_parameters,
                "architecture": p.model.architecture(), "source": settings.model_source}

    @app.post("/predict", response_model=PredictionResponse)
    def predict(request: Request, body: PixelsRequest):
        return _predict_and_log(request, body.images, source="api-json")

    @app.post("/predict/image", response_model=PredictionResponse)
    async def predict_image(request: Request, file: UploadFile = File(...)):
        data = await file.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"Image larger than {settings.max_upload_bytes} bytes")
        try:
            with Image.open(io.BytesIO(data)) as img:
                pixels = to_mnist_format(img)
        except (UnidentifiedImageError, OSError) as e:
            raise HTTPException(422, f"Could not read the uploaded file as an image: {e}") from e
        return _predict_and_log(request, pixels, source="api-image")

    @app.post("/feedback", response_model=FeedbackResponse)
    def feedback(request: Request, body: FeedbackRequest):
        record = request.app.state.store.add_feedback(body.prediction_id, body.true_label)
        if record is None:
            raise HTTPException(404, f"Unknown prediction_id {body.prediction_id}")
        try:
            metrics_log = request.app.state.metrics_log
            metrics_log.log_feedback(record)
            metrics_log.write_daily_metrics(request.app.state.store.daily_metrics(low_confidence))
        except DigitRecognizerException as e:
            logger.error(f"Feedback saved but metrics CSV not updated: {e}")
        logger.info(f"Feedback {body.prediction_id}: predicted {record['predicted']}, "
                    f"true {body.true_label} ({'correct' if record['correct'] else 'WRONG'})")
        return FeedbackResponse(prediction_id=body.prediction_id, predicted=record["predicted"],
                                true_label=body.true_label, correct=record["correct"])

    @app.get("/monitoring/summary")
    def monitoring_summary(request: Request, days: float | None = None):
        return request.app.state.store.summary(since_days=days, low_confidence=low_confidence)

    @app.get("/monitoring/daily")
    def monitoring_daily(request: Request):
        daily = request.app.state.store.daily_metrics(low_confidence)
        return JSONResponse(content=json.loads(daily.to_json(orient="records")))

    return app

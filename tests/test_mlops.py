"""Tuning, the API with its prediction log and feedback, and monitoring - on tiny synthetic data."""

import io

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from digit_recognizer.api.app import create_app
from digit_recognizer.components.hyperparameter_tuner import HyperparameterTuner
from digit_recognizer.components.model_monitoring import ModelMonitor
from digit_recognizer.components.model_trainer import ModelTrainer
from digit_recognizer.config.configuration import ConfigurationManager
from digit_recognizer.config.settings import MlflowSettings, MonitoringSettings, Settings, TuningSettings
from digit_recognizer.entity.artifact_entity import DataTransformationArtifact
from digit_recognizer.monitoring.features import MONITORED_COLUMNS, monitoring_frame
from digit_recognizer.monitoring.prediction_store import PredictionStore
from digit_recognizer.pipeline.prediction_pipeline import DigitPredictor
from digit_recognizer.tracking import ExperimentTracker
from digit_recognizer.utils.common import save_arrays, save_json

NO_MLFLOW = MlflowSettings(enabled=False)


def _synthetic(n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Learnable toy data: digit d lights up pixel block d."""
    y = rng.integers(0, 10, n)
    X = rng.random((n, 784), dtype=np.float32) * 0.1
    for d in range(10):
        X[y == d, d * 70:(d + 1) * 70] += 0.8
    return np.clip(X, 0, 1), y


@pytest.fixture
def cm(tmp_path):
    settings = Settings(
        mlflow=NO_MLFLOW,
        tuning=TuningSettings(n_trials=3, max_epochs_per_trial=2, patience_per_trial=1, pruning_startup_trials=1,
                              pruning_warmup_epochs=0, n_layers=(1, 2), layer_widths=(8, 16), batch_sizes=(32,)),
        monitoring=MonitoringSettings(min_samples=20),
    )
    return ConfigurationManager(settings, project_root=tmp_path)


@pytest.fixture
def transformation(tmp_path, rng):
    paths = {}
    for name, n in (("train", 300), ("val", 100), ("test", 100)):
        X, y = _synthetic(n, rng)
        paths[name] = tmp_path / f"{name}.npz"
        save_arrays(paths[name], X=X, y=y)
    return DataTransformationArtifact(paths["train"], paths["val"], paths["test"], num_features=784)


# ----- training callbacks and tuning ---------------------------------------
def test_callback_can_stop_training(cm, transformation, rng):
    seen = []
    config = cm.get_model_trainer_config({"hidden_layers": [8]})
    trainer = ModelTrainer(config, callbacks=[lambda epoch, m: seen.append(epoch) or epoch == 2])
    X, y = _synthetic(100, rng)
    _, history = trainer.train(X, y, X, y, verbose=False)
    assert seen == [1, 2] and len(history["val_loss"]) == 2


def test_tuner_finds_and_saves_best_params(cm, transformation):
    tuner = HyperparameterTuner(cm.get_tuning_config(), cm.get_model_trainer_config(), transformation,
                                ExperimentTracker(cm.get_mlflow_config()))
    result = tuner.initiate()
    assert result.best_params_path.exists()
    assert set(result.best_params) >= {"hidden_layers", "learning_rate", "optimizer", "batch_size"}
    assert result.n_complete >= 1
    # The saved params must be accepted by the trainer config
    cm.get_model_trainer_config(cm.load_best_params())


# ----- API, prediction log and feedback -------------------------------------
@pytest.fixture
def client(cm, saved_model_path, tmp_path):
    store = PredictionStore(tmp_path / "predictions.db")
    app = create_app(predictor=DigitPredictor(saved_model_path), store=store, config_manager=cm)
    with TestClient(app) as c:
        yield c, store


def test_predict_logs_and_feedback(client, rng):
    c, store = client
    images = rng.integers(0, 256, (3, 784)).tolist()
    r = c.post("/predict", json={"images": images})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["predictions"]) == 3 and body["model_version"].startswith("local-")
    assert "X-Request-ID" in r.headers

    logged = store.load(with_pixels=True)
    assert len(logged) == 3 and logged["pixels"].notna().all()

    pid, predicted = body["predictions"][0]["prediction_id"], body["predictions"][0]["digit"]
    fb = c.post("/feedback", json={"prediction_id": pid, "true_label": predicted})
    assert fb.status_code == 200 and fb.json()["correct"] is True
    assert c.post("/feedback", json={"prediction_id": "nope", "true_label": 1}).status_code == 404
    assert c.post("/feedback", json={"prediction_id": pid, "true_label": 11}).status_code == 422

    summary = c.get("/monitoring/summary").json()
    assert summary["predictions"] == 3 and summary["with_feedback"] == 1 and summary["live_accuracy"] == 1.0


def test_metrics_written_to_csv_folder(client, cm, rng):
    c, _ = client
    metrics_dir = cm.get_serving_config().metrics_dir
    body = c.post("/predict", json={"images": rng.integers(0, 256, (2, 784)).tolist()}).json()
    pid = body["predictions"][0]["prediction_id"]
    c.post("/feedback", json={"prediction_id": pid, "true_label": 3})

    predictions = pd.read_csv(next(metrics_dir.glob("predictions_*.csv")))
    feedback = pd.read_csv(next(metrics_dir.glob("feedback_*.csv")))
    daily = pd.read_csv(metrics_dir / "daily_metrics.csv")
    assert len(predictions) == 2 and pid in set(predictions["prediction_id"])
    assert len(feedback) == 1 and feedback["true_label"][0] == 3
    assert daily["predictions"][0] == 2 and daily["with_feedback"][0] == 1

    api_daily = c.get("/monitoring/daily").json()
    assert api_daily[0]["predictions"] == 2


def test_web_page_served(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "/predict/image" in r.text and "/feedback" in r.text


def test_predict_image_upload(client):
    c, _ = client
    img = Image.new("L", (60, 60), 255)
    img.paste(0, (25, 10, 35, 50))            # dark vertical stroke on white, like a "1"
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    r = c.post("/predict/image", files={"file": ("one.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200, r.text
    assert 0 <= r.json()["predictions"][0]["digit"] <= 9


@pytest.mark.parametrize("payload", [{"images": [[1, 2, 3]]}, {"images": [[300] * 784]}, {"images": "x"}])
def test_predict_rejects_bad_input(client, payload):
    c, store = client
    assert c.post("/predict", json=payload).status_code == 422
    assert len(store.load()) == 0


def test_bad_upload_and_health(client):
    c, _ = client
    r = c.post("/predict/image", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422
    assert c.get("/health").json()["status"] == "ok"
    assert c.get("/model").json()["parameters"] > 0


# ----- monitoring -----------------------------------------------------------
def _write_reference(cm, rng):
    config = cm.get_monitoring_config()
    X, y = _synthetic(500, rng)
    probs = np.eye(10)[y] * 0.9 + 0.01
    ref = monitoring_frame(X * 255, probs)
    ref["true_label"] = y
    config.reference_path.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(config.reference_path, index=False)
    save_json(config.test_metrics_path, {"test_accuracy": 0.98})
    return config


def _log(store, pixels, probs):
    return store.log_predictions(features=monitoring_frame(pixels, probs), probs=probs, pixels=None,
                                 model_version="test", source="test", latency_ms=1.0)


def test_monitor_needs_enough_data(cm, rng):
    config = _write_reference(cm, rng)
    result = ModelMonitor(config).initiate()
    assert result.status == "insufficient_data" and result.summary_path.exists()
    assert (config.metrics_dir / "daily_metrics.csv").exists()


def test_monitor_ok_then_alerts_on_drift_and_accuracy(cm, rng):
    config = _write_reference(cm, rng)
    store = PredictionStore(config.prediction_db_path)

    # Production traffic that looks like the reference -> ok
    X, y = _synthetic(200, rng)
    ids = _log(store, X * 255, np.eye(10)[y] * 0.9 + 0.01)
    for pid, label in zip(ids, y, strict=True):
        store.add_feedback(pid, int(label))
    ok = ModelMonitor(config).initiate()
    assert ok.status == "ok", ok.alerts
    assert ok.report_html_path.exists()

    # Very different inputs, low confidence and wrong answers -> alerts
    X_bad = np.full((200, 784), 200.0)
    probs_bad = np.full((200, 10), 0.1)
    for pid in _log(store, X_bad, probs_bad):
        store.add_feedback(pid, 9)
    bad = ModelMonitor(config).initiate()
    assert bad.status == "alert"
    text = " ".join(bad.alerts)
    assert "drift" in text.lower() and "confidence" in text and "Accuracy drop" in text


def test_monitoring_features_columns(rng):
    df = monitoring_frame(rng.integers(0, 256, (4, 784)), np.full((4, 10), 0.1))
    assert list(df.columns) == MONITORED_COLUMNS

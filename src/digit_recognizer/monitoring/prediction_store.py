"""
Production prediction log: every prediction the API makes is stored here.

    predictions table
        id               unique prediction id (returned to the client)
        created_at       UTC timestamp
        request_id       groups the images of one API request
        model_version    which model answered (file hash or registry version)
        source           "api-json", "api-image", ...
        latency_ms       time for the whole request
        predicted, confidence, probabilities
        monitoring features (see monitoring/features.py)
        pixels           the input image (optional, ServingSettings.store_inputs)
        true_label       filled in later through POST /feedback
        feedback_at

Why: with true labels coming back as feedback we can measure real accuracy in
production, and the stored inputs become new labelled training data.

SQLite is enough for one server. With several API replicas, point this at a
shared database (PostgreSQL) or ship the records to a log/queue system.
"""

import contextlib
import json
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from digit_recognizer.exception import PredictionStoreError
from digit_recognizer.logger import get_logger
from digit_recognizer.monitoring.features import NUMERIC_FEATURES

logger = get_logger(__name__)


_FEATURE_COLUMNS = [c for c in NUMERIC_FEATURES if c not in ("confidence",)]

_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS predictions (
    id            TEXT PRIMARY KEY,
    created_at    TEXT NOT NULL,
    request_id    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    source        TEXT NOT NULL,
    latency_ms    REAL,
    predicted     INTEGER NOT NULL,
    confidence    REAL NOT NULL,
    probabilities TEXT NOT NULL,
    {", ".join(f"{c} REAL" for c in _FEATURE_COLUMNS)},
    pixels        BLOB,
    true_label    INTEGER,
    feedback_at   TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
"""


class PredictionStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()   # the API may write from several threads
        try:
            with self._connect() as conn:
                conn.executescript(_SCHEMA)
        except sqlite3.Error as e:
            raise PredictionStoreError(f"Could not open prediction log {self.db_path}", e) from e

    @contextlib.contextmanager
    def _connect(self):
        """Open, commit on success / roll back on error, and always close."""
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    # ------------------------------------------------------------------
    def log_predictions(self, *, features: pd.DataFrame, probs: np.ndarray, pixels: np.ndarray | None,
                        model_version: str, source: str, latency_ms: float) -> list[str]:
        """Store one row per image; returns the new prediction ids."""
        request_id = uuid.uuid4().hex
        now = datetime.now(UTC).isoformat()
        ids, rows = [], []
        for i, row in enumerate(features.itertuples(index=False)):
            pid = uuid.uuid4().hex
            ids.append(pid)
            pixel_blob = np.asarray(pixels[i], dtype=np.uint8).tobytes() if pixels is not None else None
            rows.append((pid, now, request_id, model_version, source, latency_ms,
                         int(row.predicted), float(row.confidence),
                         json.dumps([round(float(p), 5) for p in probs[i]]),
                         *(float(getattr(row, c)) for c in _FEATURE_COLUMNS),
                         pixel_blob))
        columns = ["id", "created_at", "request_id", "model_version", "source", "latency_ms",
                   "predicted", "confidence", "probabilities", *_FEATURE_COLUMNS, "pixels"]
        sql = f"INSERT INTO predictions ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})"
        try:
            with self._lock, self._connect() as conn:
                conn.executemany(sql, rows)
        except sqlite3.Error as e:
            raise PredictionStoreError("Could not write to the prediction log", e) from e
        return ids

    def add_feedback(self, prediction_id: str, true_label: int) -> dict | None:
        """Record the correct digit for an earlier prediction. Returns the record, or None if the id is unknown."""
        try:
            with self._lock, self._connect() as conn:
                cur = conn.execute("UPDATE predictions SET true_label = ?, feedback_at = ? WHERE id = ?",
                                   (int(true_label), datetime.now(UTC).isoformat(), prediction_id))
                if cur.rowcount == 0:
                    return None   # unknown id
                row = conn.execute("SELECT id, model_version, predicted, confidence, true_label "
                                   "FROM predictions WHERE id = ?",
                                   (prediction_id,)).fetchone()
        except sqlite3.Error as e:
            raise PredictionStoreError("Could not save feedback", e) from e
        return {**dict(row), "correct": row["predicted"] == row["true_label"]}

    def load(self, since_days: float | None = None, with_pixels: bool = False) -> pd.DataFrame:
        """Predictions (newest last), optionally only those from the last `since_days` days."""
        columns = "*" if with_pixels else "id, created_at, request_id, model_version, source, latency_ms, " \
                  "predicted, confidence, probabilities, " + ", ".join(_FEATURE_COLUMNS) + \
                  ", true_label, feedback_at"
        sql, args = f"SELECT {columns} FROM predictions", ()
        if since_days is not None:
            sql += " WHERE created_at >= ?"
            args = ((datetime.now(UTC) - timedelta(days=since_days)).isoformat(),)
        try:
            with self._connect() as conn:
                df = pd.read_sql_query(sql + " ORDER BY created_at", conn, params=args)
        except (sqlite3.Error, pd.errors.DatabaseError) as e:
            raise PredictionStoreError("Could not read the prediction log", e) from e
        if not df.empty:
            df["created_at"] = pd.to_datetime(df["created_at"], format="ISO8601")
        return df

    def summary(self, since_days: float | None = None, low_confidence: float = 0.6) -> dict:
        """Quick live statistics for the /monitoring/summary endpoint."""
        df = self.load(since_days)
        if df.empty:
            return {"predictions": 0}
        labelled = df.dropna(subset=["true_label"])
        return {
            "predictions": int(len(df)),
            "first": df["created_at"].min().isoformat(),
            "last": df["created_at"].max().isoformat(),
            "mean_confidence": round(float(df["confidence"].mean()), 4),
            "low_confidence_rate": round(float((df["confidence"] < low_confidence).mean()), 4),
            "mean_latency_ms": round(float(df["latency_ms"].mean()), 2),
            "predicted_distribution": {str(k): int(v) for k, v in df["predicted"].value_counts().sort_index().items()},
            "with_feedback": int(len(labelled)),
            "live_accuracy": (round(float((labelled["predicted"] == labelled["true_label"]).mean()), 4)
                              if len(labelled) else None),
            "model_versions": sorted(df["model_version"].unique().tolist()),
        }

    def daily_metrics(self, low_confidence: float = 0.6) -> pd.DataFrame:
        """One row per day (UTC): volume, confidence, latency and accuracy on feedback."""
        columns = ["date", "predictions", "mean_confidence", "low_confidence_rate", "mean_latency_ms",
                   "with_feedback", "live_accuracy", "model_versions"]
        df = self.load()
        if df.empty:
            return pd.DataFrame(columns=columns)
        df["date"] = df["created_at"].dt.strftime("%Y-%m-%d")
        df["low"] = (df["confidence"] < low_confidence).astype(float)
        df["correct"] = (df["predicted"] == df["true_label"]).astype(float).where(df["true_label"].notna())
        g = df.groupby("date")
        daily = pd.DataFrame({
            "predictions": g.size(),
            "mean_confidence": g["confidence"].mean().round(4),
            "low_confidence_rate": g["low"].mean().round(4),
            "mean_latency_ms": g["latency_ms"].mean().round(2),
            "with_feedback": g["true_label"].count(),
            "live_accuracy": g["correct"].mean().round(4),
            "model_versions": g["model_version"].agg(lambda s: " ".join(sorted(s.unique()))),
        }).reset_index()
        return daily[columns]

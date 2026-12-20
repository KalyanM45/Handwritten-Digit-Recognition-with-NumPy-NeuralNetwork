"""
Human-readable production metrics: plain CSV files in production/metrics/.

    predictions_2026-12-20.csv   one row per prediction    (written by the API, live)
    feedback_2026-12-20.csv      one row per feedback      (written by the API, live)
    daily_metrics.csv            one row per day: volume, confidence, latency,
                                 live accuracy             (refreshed by the API on feedback
                                                            and by `python main.py monitor`)

The SQLite prediction log stays the source of truth (monitoring reads it, and it
keeps the input pixels). These files are for people: open them in Excel, compare
days, or ship them to a log system. A new file starts every day (UTC).

Note: if a CSV is open in Excel, Windows locks it and appending fails. The API
then logs an ERROR but still answers the request; close Excel to resume.
"""

import csv
import json
import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from digit_recognizer.exception import PredictionStoreError

PREDICTION_FIELDS = ["prediction_id", "created_at", "model_version", "source", "predicted",
                     "confidence", "latency_ms", "probabilities"]
FEEDBACK_FIELDS = ["prediction_id", "feedback_at", "model_version", "predicted", "true_label",
                   "correct", "confidence"]


class CsvMetricsLog:
    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _append(self, prefix: str, fields: list[str], rows: list[dict]) -> Path:
        path = self.root_dir / f"{prefix}_{datetime.now(UTC):%Y-%m-%d}.csv"
        try:
            with self._lock:
                is_new = not path.exists()
                with path.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=fields)
                    if is_new:
                        writer.writeheader()
                    writer.writerows(rows)
        except OSError as e:
            raise PredictionStoreError(f"Could not write {path.name} (is it open in Excel?)", e) from e
        return path

    def log_predictions(self, ids: list[str], results: list[dict], model_version: str, source: str,
                        latency_ms: float) -> Path:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        rows = [{"prediction_id": pid, "created_at": now, "model_version": model_version, "source": source,
                 "predicted": r["digit"], "confidence": round(r["confidence"], 4),
                 "latency_ms": round(latency_ms, 2), "probabilities": json.dumps(r["probabilities"])}
                for pid, r in zip(ids, results, strict=True)]
        return self._append("predictions", PREDICTION_FIELDS, rows)

    def log_feedback(self, record: dict) -> Path:
        row = {"prediction_id": record["id"], "feedback_at": datetime.now(UTC).isoformat(timespec="seconds"),
               "model_version": record["model_version"], "predicted": record["predicted"],
               "true_label": record["true_label"], "correct": record["correct"],
               "confidence": round(record["confidence"], 4)}
        return self._append("feedback", FEEDBACK_FIELDS, [row])

    def write_daily_metrics(self, daily: pd.DataFrame) -> Path:
        path = self.root_dir / "daily_metrics.csv"
        try:
            with self._lock:
                daily.to_csv(path, index=False)
        except OSError as e:
            raise PredictionStoreError(f"Could not write {path.name} (is it open in Excel?)", e) from e
        return path

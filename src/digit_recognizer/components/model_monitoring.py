"""
Production monitoring: is the deployed model still doing well?

Compares recent production predictions (prediction log) with the test-set
reference saved at evaluation time, using Evidently.

    Data drift          do today's inputs look like the data we trained on?
                        (ink amount, digit size and position, confidence, predicted digit mix)
                        -> drift_report.html
    Model performance   for predictions that received feedback (the true digit),
                        accuracy / precision / recall per digit vs the test set
                        -> performance_report.html
    Health checks       share of low-confidence predictions, volume

Any problem becomes an alert: logged as WARNING (so log-based alerting can
pick it up), written to summary.json and tracked in MLflow over time.
Typical reaction to alerts: label the logged inputs, add them to the training
data, retrain (`python main.py tune` / `train --best-params`) and redeploy.

Run on a schedule (cron / Airflow / GitHub Actions), e.g. daily:
    python main.py monitor
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from digit_recognizer.entity.artifact_entity import MonitoringArtifact
from digit_recognizer.entity.config_entity import MonitoringConfig
from digit_recognizer.exception import DigitRecognizerException, MonitoringError
from digit_recognizer.logger import get_logger
from digit_recognizer.monitoring.csv_log import CsvMetricsLog
from digit_recognizer.monitoring.features import CATEGORICAL_FEATURES, MONITORED_COLUMNS, NUMERIC_FEATURES
from digit_recognizer.monitoring.prediction_store import PredictionStore
from digit_recognizer.tracking import ExperimentTracker
from digit_recognizer.utils.common import load_json, save_json

logger = get_logger(__name__)


class ModelMonitor:
    def __init__(self, config: MonitoringConfig, tracker: ExperimentTracker | None = None,
                 window_days: float | None = None) -> None:
        self.config = config
        self.s = config.settings
        self.tracker = tracker
        self.window_days = window_days if window_days is not None else self.s.window_days

    def initiate(self) -> MonitoringArtifact:
        try:
            reference = self._load_reference()
            store = PredictionStore(self.config.prediction_db_path)
            current = store.load(since_days=self.window_days)
            daily_path = CsvMetricsLog(self.config.metrics_dir).write_daily_metrics(
                store.daily_metrics(self.s.low_confidence))
            logger.info(f"Daily metrics written to {daily_path}")
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            summary = {"created_at": datetime.now(UTC).isoformat(), "window_days": self.window_days,
                       "predictions": int(len(current)), "reference_rows": int(len(reference))}

            if len(current) < self.s.min_samples:
                logger.warning(f"Only {len(current)} predictions in the last {self.window_days} days "
                               f"(need {self.s.min_samples}) - not enough for a drift check")
                return self._save(summary, status="insufficient_data", alerts=[], html=None, stamp=stamp)

            current["predicted"] = current["predicted"].astype(int)
            alerts: list[str] = []
            drift_html = self.config.root_dir / f"drift_report_{stamp}.html"
            summary["drift"] = self._drift(reference, current, drift_html, alerts)
            summary["health"] = self._health(current, alerts)
            summary["performance"] = self._performance(reference, current, stamp, alerts)
            return self._save(summary, status="alert" if alerts else "ok", alerts=alerts, html=drift_html,
                              stamp=stamp)
        except DigitRecognizerException:
            raise
        except Exception as e:
            raise MonitoringError("Building the monitoring report failed", e) from e

    # ------------------------------------------------------------------
    def _load_reference(self) -> pd.DataFrame:
        if not self.config.reference_path.exists():
            raise MonitoringError(f"No reference data at {self.config.reference_path}. "
                                  f"Run `python main.py train` first.")
        return pd.read_csv(self.config.reference_path)

    @staticmethod
    def _dataset(df: pd.DataFrame, with_target: bool = False):
        from evidently import DataDefinition, Dataset, MulticlassClassification

        definition = DataDefinition(
            numerical_columns=NUMERIC_FEATURES,
            categorical_columns=CATEGORICAL_FEATURES + (["true_label"] if with_target else []),
            classification=([MulticlassClassification(target="true_label", prediction_labels="predicted")]
                            if with_target else None),
        )
        columns = MONITORED_COLUMNS + (["true_label"] if with_target else [])
        data = df[columns].copy()
        # Evidently's histograms crash on a constant column (e.g. the same image sent many
        # times). A negligible jitter (1e-9) avoids that without changing any test result.
        noise = np.random.default_rng(0).normal(0, 1e-9, (len(data), len(NUMERIC_FEATURES)))
        data[NUMERIC_FEATURES] = data[NUMERIC_FEATURES].astype(float) + noise
        return Dataset.from_pandas(data, data_definition=definition)

    def _drift(self, reference: pd.DataFrame, current: pd.DataFrame, html_path, alerts: list) -> dict:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset(columns=MONITORED_COLUMNS, drift_share=self.s.drift_share_threshold)])
        snapshot = report.run(current_data=self._dataset(current), reference_data=self._dataset(reference))
        snapshot.save_html(str(html_path))

        columns, share = {}, 0.0
        for metric in snapshot.dict()["metrics"]:
            cfg = metric["config"]
            if cfg["type"].endswith("ValueDrift"):
                method, threshold, value = cfg.get("method", ""), cfg.get("threshold"), float(metric["value"])
                # p-value tests drift when value < threshold; distance metrics when value >= threshold
                drifted = value < threshold if "p_value" in method else value >= threshold
                columns[cfg["column"]] = {"method": method, "score": round(value, 5), "drifted": bool(drifted)}
            elif cfg["type"].endswith("DriftedColumnsCount"):
                share = float(metric["value"]["share"])

        drifted = [c for c, r in columns.items() if r["drifted"]]
        if share >= self.s.drift_share_threshold:
            alerts.append(f"Data drift: {len(drifted)}/{len(columns)} monitored columns drifted ({', '.join(drifted)})")
        elif drifted:
            logger.info(f"Some columns drifted (below the alert threshold): {drifted}")
        return {"drift_share": round(share, 4), "drifted_columns": drifted, "columns": columns}

    def _health(self, current: pd.DataFrame, alerts: list) -> dict:
        low_rate = float((current["confidence"] < self.s.low_confidence).mean())
        if low_rate > self.s.max_low_confidence_rate:
            alerts.append(f"{low_rate:.1%} of predictions have confidence < {self.s.low_confidence} "
                          f"(limit {self.s.max_low_confidence_rate:.0%}) - inputs may not look like training data")
        return {
            "mean_confidence": round(float(current["confidence"].mean()), 4),
            "low_confidence_rate": round(low_rate, 4),
            "mean_latency_ms": round(float(current["latency_ms"].mean()), 2),
            "predicted_distribution": {str(k): int(v) for k, v in
                                       current["predicted"].value_counts().sort_index().items()},
            "model_versions": sorted(current["model_version"].unique().tolist()),
        }

    def _performance(self, reference: pd.DataFrame, current: pd.DataFrame, stamp: str, alerts: list) -> dict:
        labelled = current.dropna(subset=["true_label"]).copy()
        result = {"with_feedback": int(len(labelled)), "live_accuracy": None, "test_accuracy": None}
        if self.config.test_metrics_path.exists():
            result["test_accuracy"] = load_json(self.config.test_metrics_path).get("test_accuracy")
        if len(labelled) < self.s.min_samples:
            logger.info(f"{len(labelled)} predictions with feedback - need {self.s.min_samples} "
                        f"to judge live accuracy")
            return result

        labelled["true_label"] = labelled["true_label"].astype(int)
        live = float((labelled["predicted"] == labelled["true_label"]).mean())
        result["live_accuracy"] = round(live, 4)

        from evidently import Report
        from evidently.presets import ClassificationPreset

        html_path = self.config.root_dir / f"performance_report_{stamp}.html"
        snapshot = Report([ClassificationPreset()]).run(
            current_data=self._dataset(labelled, with_target=True),
            reference_data=self._dataset(reference, with_target=True))
        snapshot.save_html(str(html_path))
        result["report"] = str(html_path)

        test_acc = result["test_accuracy"]
        if test_acc is not None and live < test_acc - self.s.max_accuracy_drop:
            alerts.append(f"Accuracy drop: live {live:.4f} vs test {test_acc:.4f} "
                          f"(allowed drop {self.s.max_accuracy_drop})")
        return result

    # ------------------------------------------------------------------
    def _save(self, summary: dict, status: str, alerts: list, html, stamp: str) -> MonitoringArtifact:
        summary.update({"status": status, "alerts": alerts})
        path = self.config.root_dir / f"summary_{stamp}.json"
        save_json(path, summary)
        save_json(self.config.root_dir / "latest_summary.json", summary)

        for alert in alerts:
            logger.warning(f"MONITORING ALERT: {alert}")
        logger.info(f"Monitoring status: {status.upper()} ({summary['predictions']} predictions) - {path}")

        if self.tracker is not None:
            with self.tracker.start_run(f"monitor-{stamp}",
                                        experiment_name=self.tracker.config.experiment_name + "-monitoring",
                                        tags={"stage": "monitoring", "status": status}):
                metrics = {"predictions": summary["predictions"], "alerts": len(alerts)}
                if "drift" in summary:
                    metrics["drift_share"] = summary["drift"]["drift_share"]
                    metrics["low_confidence_rate"] = summary["health"]["low_confidence_rate"]
                    metrics["mean_confidence"] = summary["health"]["mean_confidence"]
                    if summary["performance"]["live_accuracy"] is not None:
                        metrics["live_accuracy"] = summary["performance"]["live_accuracy"]
                self.tracker.log_metrics(metrics)
                self.tracker.log_artifacts(path, html)
        return MonitoringArtifact(report_html_path=html, summary_path=path, status=status, alerts=alerts)

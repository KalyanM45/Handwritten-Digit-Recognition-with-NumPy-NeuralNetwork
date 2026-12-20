# Digit Recognizer — ANN from Scratch, with MLOps

Handwritten digit recognition (MNIST) with an **artificial neural network written from scratch in NumPy**
(no PyTorch or Keras: forward pass, backprop and optimizers are all hand-written). It is built as a
production-style project with:

- a modular pipeline, OOP, logging, custom exceptions and tests
- **hyperparameter tuning** (Optuna), **experiment tracking and a model registry** (MLflow) and
  **data and pipeline versioning** (DVC)
- a **REST API** (FastAPI) that logs every production prediction and accepts **feedback**
- **monitoring** (Evidently) for data drift and live accuracy

> This is an **ANN** (fully connected network): images are flattened to 784 numbers and passed through
> Dense layers. A CNN comes later in the roadmap.

---

## All inputs live in one Python file

**`src/digit_recognizer/config/settings.py`** holds every setting: data, model, training, the tuning
search space, MLflow, serving, monitoring and paths. Each group is a frozen dataclass:

```python
@dataclass(frozen=True)
class ModelSettings:
    hidden_layers: tuple[int, ...] = (256, 128)
    activation: str = "relu"
    dropout: float = 0.2
```

`ConfigurationManager` validates the settings at start-up (for example an unknown activation or a
negative learning rate), so mistakes fail immediately instead of halfway through training. Components
only receive their own typed config, never the whole settings module.

---

## The workflow: train here, deploy, monitor

```
 ┌───────────── train (here) ─────────────┐      ┌──────── production ────────┐
 prepare-data ──► tune ──► train --best-params ──► serve ──► monitor ──┐
   download        Optuna      retrain, test,       API logs     drift + live   │
   validate        30 trials   register in          every        accuracy       │
   split           on val set  MLflow (champion)    prediction   alerts         │
      ▲                                                                         │
      └──────────── retrain with new labelled production data ◄─────────────────┘
```

Requires **Python 3.11+**.

```bash
# setup
git clone <your-repo-url> digit-recognizer-ann && cd digit-recognizer-ann
python -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python main.py gradcheck                   # backprop is correct?
pytest                                     # 51 tests

# 1. find the best hyperparameters (validation set only)
python main.py tune --trials 30
# 2. retrain with them, evaluate once on the test set, register if accepted
python main.py train --best-params
# 3. compare all runs and trials in the browser
python main.py ui                          # http://127.0.0.1:5000
# 4. serve
python main.py serve                       # web page http://localhost:8000  |  API docs /docs
# 5. check production health (run daily on a schedule)
python main.py monitor
```

`dvc repro` runs steps 1–2 as a reproducible pipeline, re-running only the stages whose inputs changed.

**After cloning there is no trained model.** The data and `model.npz` are versioned by DVC, not
Git, so run `python main.py train --best-params` once (about 3 minutes on a CPU; MNIST downloads
automatically) before `serve`. The tuned hyperparameters (`artifacts/tuning/best_params.json`) and the
latest results (`metrics.json`, `training_curves.png`, `confusion_matrix.png`) are in Git.

---

## How do we pick the layers and the epochs? (Optuna)

Nothing in the architecture is fixed by hand. `TuningSettings` defines a **search space**:

| Searched | Range (default) |
|---|---|
| number of hidden layers | 1–3 |
| width of each layer | 64, 128, 256, 512 |
| activation | relu, tanh |
| dropout | 0.0–0.5 |
| optimizer | sgd, adam |
| learning rate | log scale, a separate range for each optimizer |
| momentum (sgd) | 0.5–0.95 |
| weight decay | 1e-6 – 1e-3 (log scale) |
| batch size | 32, 64, 128 |

- **TPE sampler.** It learns from finished trials which regions of the search space look promising,
  which is smarter than a grid or random search.
- **Median pruner.** It stops a trial at epoch *k* when its validation loss is worse than the median of
  earlier trials at epoch *k*, which saves a lot of CPU time.
- **Epochs are not searched.** Every run uses early stopping: it stops when validation loss stops
  improving and restores the best epoch's weights. Choosing epochs by hand would only add noise, so
  `max_epochs` is just a safety limit.
- **Selection uses the validation set only.** The test set is used once, by `train`, so the reported
  accuracy stays honest.
- The study is stored in `artifacts/tuning/optuna.db`, so running `tune` again **adds** trials instead of
  starting over.

Output: `artifacts/tuning/best_params.json`, `trials.csv`, `optimization_history.png` and
`param_importances.png` (which hyperparameters mattered most).

---

## MLOps stack

| Need | Tool | In this project |
|---|---|---|
| Hyperparameter tuning | **Optuna** | `components/hyperparameter_tuner.py` |
| Experiment tracking | **MLflow** | every train run and every tuning trial (as child runs): params, per-epoch metrics, plots, data version, git commit |
| Model registry | **MLflow** | accepted models are registered and given the `@champion` alias; the API can serve straight from the registry |
| Data and pipeline versioning | **DVC** | `dvc.yaml`: `prepare_data → tune → train`; raw data cached by DVC, not Git |
| Serving | **FastAPI** | `api/app.py` |
| Production logging | **SQLite** prediction log | `production/predictions.db` (use PostgreSQL with several servers) |
| Monitoring | **Evidently** | `components/model_monitoring.py`: drift and classification reports |

MLflow data is stored locally in `mlflow.db` and `mlartifacts/`. To share it with a team, set
`MlflowSettings.tracking_uri` to an MLflow server.

---

## Production: logging and evaluating the deployed model

### The API

| Endpoint | Purpose |
|---|---|
| `GET /` | **web page**: draw or upload a digit, see the prediction and probability bars, answer "Was this right?", see live metrics |
| `POST /predict` | JSON pixels (28×28 or 784, single image or batch) → digits; **logged** |
| `POST /predict/image` | image upload (PNG/JPG) → digit; **logged** |
| `POST /feedback` | `{"prediction_id": "...", "true_label": 7}`, the correct answer for an earlier prediction |
| `GET /monitoring/summary?days=7` | live volume, confidence, latency, digit mix, accuracy on feedback |
| `GET /monitoring/daily` | the same, one row per day |
| `GET /health`, `GET /model` | liveness, loaded model version and architecture |

### What gets logged, at three levels

1. **Request log** (`logs/digit_recognizer.log`): every HTTP request with an `X-Request-ID`, path,
   status and latency.
2. **Prediction log** (`production/predictions.db`): each prediction with its id, timestamp, model
   version, probabilities, input features and (optionally) the input pixels.
   The same predictions also go to readable **daily CSV files** in `production/metrics/`:

   | File | Written | Content |
   |---|---|---|
   | `predictions_YYYY-MM-DD.csv` | every prediction | id, time, model version, digit, confidence, latency, probabilities |
   | `feedback_YYYY-MM-DD.csv` | every feedback | id, predicted, true label, correct |
   | `daily_metrics.csv` | on feedback and on `monitor` | per day: predictions, mean confidence, uncertain rate, latency, live accuracy |

   If one of these files is open in Excel, Windows locks it. The API keeps answering requests but
   logs an ERROR until you close the file.
3. **Feedback**: the true label, joined to the prediction. This is how **real-world accuracy** is
   measured. In an app, this would be a "Was this right?" button.

### Evaluating production (`python main.py monitor`)

This compares the last `window_days` of production traffic with the **test-set reference** saved during
training (`artifacts/model_evaluation/reference.csv`):

| Check | How | Alert when |
|---|---|---|
| Data drift | Evidently on image features (ink amount, digit size and position) plus confidence and the predicted-digit mix | ≥ `drift_share_threshold` of the columns drift |
| Live accuracy | predictions with feedback vs test accuracy; Evidently classification report | live accuracy < test accuracy − `max_accuracy_drop` |
| Uncertainty | share of predictions below `low_confidence` | > `max_low_confidence_rate` |

Outputs go to `production/reports/`: HTML reports, `summary_*.json` and `latest_summary.json`. Alerts
are logged as WARNING and tracked over time in the MLflow experiment `digit-recognizer-ann-monitoring`.
The command **exits with code 2 when there is an alert**, so a scheduler (cron, Airflow, GitHub Actions)
can notify someone.

**When an alert fires:** label the logged inputs (they are stored in the prediction log), add them to the
training data, run `tune` and `train` again and redeploy. The registry keeps every version, so you can
roll back.

---

## Project structure

```
digit-recognizer-ann/
├── src/digit_recognizer/
│   ├── config/
│   │   ├── settings.py           ALL inputs (data, model, training, tuning, MLflow, serving, monitoring)
│   │   └── configuration.py      ConfigurationManager: validates settings -> typed config per stage
│   ├── constants.py, exception.py, logger.py
│   ├── entity/                   config_entity.py, artifact_entity.py (dataclasses)
│   ├── nn/                       the from-scratch NumPy network: layers, losses, optimizers, network, gradcheck
│   ├── components/
│   │   ├── data_ingestion.py, data_validation.py, data_transformation.py
│   │   ├── model_trainer.py      training loop, early stopping, per-epoch callbacks
│   │   ├── model_evaluation.py   test metrics, plots, monitoring reference
│   │   ├── hyperparameter_tuner.py   Optuna search
│   │   └── model_monitoring.py   Evidently drift + live performance
│   ├── pipeline/
│   │   ├── training_pipeline.py  TrainingPipeline, TuningPipeline (with MLflow tracking)
│   │   └── prediction_pipeline.py DigitPredictor
│   ├── tracking/                 MLflow tracker + pyfunc model wrapper
│   ├── monitoring/               monitoring features, prediction store (SQLite), daily CSV metrics
│   ├── api/                      FastAPI app, request/response schemas, static/index.html (web page)
│   └── utils/                    JSON/NPZ helpers, IDX reader, image preprocessing, plots
├── tests/                        pytest (nn, config, pipeline, tuning, API, monitoring)
├── dvc.yaml                      reproducible pipeline
├── main.py                       CLI: prepare-data | tune | train | ui | serve | monitor | predict | gradcheck
├── pyproject.toml, requirements.txt
```

These are git-ignored and generated at runtime:
- `artifacts/` (except `best_params.json` and `metrics.json`)
- `logs/`
- `mlflow.db` and `mlartifacts/`
- `production/` (`predictions.db`, `metrics/` daily CSVs, `reports/` monitoring reports)

---

## Design decisions

**One settings file.** Every input is in typed Python (IDE autocomplete, no YAML typos) and validated at
start-up.

**Custom exceptions.** One per stage (`DataIngestionError`, `HyperparameterTuningError`,
`PredictionStoreError`, ...). Each wraps the original cause with its file and line.

**Tracking never breaks training.** If MLflow is unavailable, a warning is logged and the run
continues. Likewise, if the prediction log fails, the user still gets the prediction and an ERROR is
logged.

**Same preprocessing everywhere.** `preprocess_images()` and the monitoring features are shared by
training, evaluation and serving, so there is no training/serving skew.

**Real-world images.** `utils/image.py` converts photos and drawings into MNIST style: invert, crop,
resize to 20×20 and center by mass.

---

## Roadmap

- [x] NumPy neural network library (layers, loss, optimizers, gradient check)
- [x] Modular training pipeline with settings, logging, exceptions
- [x] Hyperparameter tuning (Optuna), experiment tracking and registry (MLflow), DVC pipeline
- [x] REST API with prediction logging, feedback and monitoring (Evidently)
- [ ] Docker image and cloud deployment
- [ ] Web UI for drawing digits (Streamlit or HTML canvas)
- [ ] PyTorch version of the same model (`backend` setting)

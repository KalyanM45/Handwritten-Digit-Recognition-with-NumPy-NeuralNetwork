"""
Command-line entry point. All settings live in src/digit_recognizer/config/settings.py.

    python main.py prepare-data                   download, validate and split the data (stages 1-3)
    python main.py tune --trials 30               search for the best hyperparameters (Optuna)
    python main.py train --best-params            train with them (or without the flag: settings.py values)
    python main.py ui                             open the MLflow dashboard to compare runs
    python main.py serve                          start the REST API (logs every prediction)
    python main.py monitor                        drift + live-accuracy report on production traffic
    python main.py predict --image digit.png      predict one or more image files
    python main.py predict --test-samples 10      predict random images from the test set
    python main.py gradcheck                      verify backprop numerically
"""

import argparse
import json
import os
import subprocess
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # silence MLflow's start-up banner

import numpy as np

from digit_recognizer.exception import DigitRecognizerException
from digit_recognizer.logger import get_logger

logger = get_logger("main")


def cmd_train(args) -> int:
    from digit_recognizer.pipeline.training_pipeline import TrainingPipeline

    result = TrainingPipeline(use_best_params=args.best_params).run()
    print(f"\nTest accuracy: {result.test_accuracy:.4f} "
          f"({'accepted' if result.is_accepted else 'NOT accepted'}) - details in {result.metrics_path}")
    return 0


def cmd_prepare_data(_args) -> int:
    from digit_recognizer.config.configuration import ConfigurationManager
    from digit_recognizer.pipeline.training_pipeline import data_version, prepare_data

    ingestion, transformation = prepare_data(ConfigurationManager(), total=3)
    print(f"\nData ready (version {data_version(ingestion)}): {transformation.train_path.parent}")
    return 0


def cmd_tune(args) -> int:
    from digit_recognizer.pipeline.training_pipeline import TuningPipeline

    result = TuningPipeline(n_trials=args.trials).run()
    print(f"\nBest validation loss {result.best_val_loss:.4f} "
          f"({result.n_complete} complete, {result.n_pruned} pruned trials)")
    print(json.dumps(result.best_params, indent=2))
    print(f"Saved to {result.best_params_path}\nNext: python main.py train --best-params")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from digit_recognizer.config.settings import SETTINGS

    uvicorn.run("digit_recognizer.api.app:create_app", factory=True,
                host=args.host or SETTINGS.serving.host, port=args.port or SETTINGS.serving.port,
                reload=args.reload, log_level="info")
    return 0


def cmd_monitor(args) -> int:
    from digit_recognizer.components.model_monitoring import ModelMonitor
    from digit_recognizer.config.configuration import ConfigurationManager
    from digit_recognizer.tracking import ExperimentTracker

    cm = ConfigurationManager()
    result = ModelMonitor(cm.get_monitoring_config(), ExperimentTracker(cm.get_mlflow_config()),
                          window_days=args.days).initiate()
    print(f"\nStatus: {result.status.upper()}")
    for alert in result.alerts:
        print(f"  ALERT: {alert}")
    if result.report_html_path:
        print(f"Drift report: {result.report_html_path}")
    print(f"Summary:      {result.summary_path}")
    return 2 if result.status == "alert" else 0   # non-zero exit lets a scheduler raise an alarm


def cmd_ui(args) -> int:
    from digit_recognizer.config.configuration import ConfigurationManager

    uri = ConfigurationManager().get_mlflow_config().tracking_uri
    print(f"MLflow UI on http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    return subprocess.call([sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", uri,
                            "--port", str(args.port)])


def cmd_predict(args) -> int:
    from digit_recognizer.pipeline.prediction_pipeline import DigitPredictor

    predictor = DigitPredictor()

    if args.image:
        for path in args.image:
            result = predictor.predict_image(path)
            top3 = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])[:3]
            print(f"{path}: digit {result['digit']} ({result['confidence']:.1%})  top-3 {top3}")
        return 0

    # --test-samples: pick random test images and compare with the true labels
    from digit_recognizer.config.configuration import ConfigurationManager
    from digit_recognizer.utils.common import load_arrays

    test_path = ConfigurationManager().get_data_transformation_config().test_path
    if not test_path.exists():
        raise DigitRecognizerException(f"No test data at {test_path}. Run `python main.py train` first.")
    test = load_arrays(test_path)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(test["y"]), size=args.test_samples, replace=False)
    pixels = (test["X"][idx] * 255).round()  # back to raw 0..255 pixels, as a real client would send
    results = predictor.predict(pixels)

    correct = 0
    for i, r in zip(idx, results, strict=True):
        ok = r["digit"] == test["y"][i]
        correct += ok
        print(f"test #{i:5d}: true {test['y'][i]}  predicted {r['digit']} ({r['confidence']:.1%}) "
              f"{'OK' if ok else 'WRONG'}")
    print(f"\n{correct}/{len(idx)} correct")
    if args.json:
        print(json.dumps(results[0], indent=2))
    return 0


def cmd_gradcheck(_args) -> int:
    from digit_recognizer.nn.gradcheck import run_default_check

    all_ok = True
    for activation in ("relu", "sigmoid", "tanh"):
        errors = run_default_check(activation)
        worst = max(errors.values())
        ok = worst < 1e-6
        all_ok &= ok
        print(f"{activation:<8} worst relative error {worst:.2e}  {'OK' if ok else 'CHECK!'}")
    print("\nBackprop is correct." if all_ok else "\nGradient mismatch - check backward() methods.")
    return 0 if all_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MNIST digit classifier - neural network in pure NumPy")
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="run the full training pipeline")
    train.add_argument("--best-params", action="store_true",
                       help="use the hyperparameters found by `tune` (artifacts/tuning/best_params.json)")
    train.set_defaults(func=cmd_train)

    sub.add_parser("prepare-data", help="download, validate and split the data").set_defaults(func=cmd_prepare_data)

    tune = sub.add_parser("tune", help="search for the best hyperparameters with Optuna")
    tune.add_argument("--trials", type=int, default=None, help="number of trials (default: TuningSettings.n_trials)")
    tune.set_defaults(func=cmd_tune)

    serve = sub.add_parser("serve", help="start the REST API")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true", help="auto-reload on code changes (development)")
    serve.set_defaults(func=cmd_serve)

    monitor = sub.add_parser("monitor", help="drift and performance report on production predictions")
    monitor.add_argument("--days", type=float, default=None, help="look-back window (default: settings)")
    monitor.set_defaults(func=cmd_monitor)

    ui = sub.add_parser("ui", help="open the MLflow tracking UI")
    ui.add_argument("--port", type=int, default=5000)
    ui.set_defaults(func=cmd_ui)

    predict = sub.add_parser("predict", help="predict digits with the trained model")
    group = predict.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", nargs="+", help="image file(s) of handwritten digits")
    group.add_argument("--test-samples", type=int, help="predict N random test-set images")
    predict.add_argument("--seed", type=int, default=None, help="random seed for --test-samples")
    predict.add_argument("--json", action="store_true", help="also print the full JSON of the first result")
    predict.set_defaults(func=cmd_predict)

    sub.add_parser("gradcheck", help="verify backprop numerically").set_defaults(func=cmd_gradcheck)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except DigitRecognizerException as e:
        logger.error(str(e))
        return 1
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")
        return 130


if __name__ == "__main__":
    sys.exit(main())

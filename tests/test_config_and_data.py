import dataclasses

import numpy as np
import pytest

from digit_recognizer.components.data_transformation import DataTransformation, preprocess_images
from digit_recognizer.config.configuration import ConfigurationManager
from digit_recognizer.config.settings import SETTINGS, ModelSettings, ServingSettings, Settings, TrainingSettings
from digit_recognizer.exception import ConfigurationError
from digit_recognizer.utils.common import save_json


def test_default_settings_build_every_config(tmp_path):
    cm = ConfigurationManager(project_root=tmp_path)
    trainer = cm.get_model_trainer_config()
    assert trainer.hidden_layers == SETTINGS.model.hidden_layers
    assert trainer.epochs == SETTINGS.training.max_epochs
    assert trainer.model_path.parent.exists()
    assert cm.get_data_transformation_config().val_size == SETTINGS.data.val_size
    assert cm.get_mlflow_config().tracking_uri.startswith("sqlite:///")
    assert cm.get_tuning_config().search.n_trials > 0
    assert cm.get_serving_config().prediction_db_path.parent.exists()
    assert cm.get_monitoring_config().root_dir.exists()


@pytest.mark.parametrize("bad", [
    Settings(model=ModelSettings(activation="softmax")),
    Settings(model=ModelSettings(hidden_layers=())),
    Settings(model=ModelSettings(dropout=1.0)),
    Settings(training=TrainingSettings(optimizer="rmsprop")),
    Settings(training=TrainingSettings(learning_rate=0)),
    Settings(serving=ServingSettings(model_source="s3")),
])
def test_invalid_settings_rejected(tmp_path, bad):
    with pytest.raises(ConfigurationError):
        ConfigurationManager(bad, project_root=tmp_path)


def test_overrides_replace_values(tmp_path):
    cm = ConfigurationManager(project_root=tmp_path)
    cfg = cm.get_model_trainer_config({"hidden_layers": [64, 32], "learning_rate": 0.01, "optimizer": "adam"})
    assert cfg.hidden_layers == (64, 32) and cfg.learning_rate == 0.01 and cfg.optimizer == "adam"
    with pytest.raises(ConfigurationError, match="Unknown"):
        cm.get_model_trainer_config({"layers": [1]})


def test_load_best_params(tmp_path):
    cm = ConfigurationManager(project_root=tmp_path)
    with pytest.raises(ConfigurationError, match="tune"):
        cm.load_best_params()
    save_json(cm.get_tuning_config().best_params_path,
              {"params": {"hidden_layers": [128], "dropout": 0.1}, "best_val_loss": 0.1})
    assert cm.load_best_params() == {"hidden_layers": [128], "dropout": 0.1}


def test_settings_are_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        SETTINGS.seed = 1


def test_preprocess_scales_and_flattens():
    images = np.full((2, 28, 28), 255, dtype=np.uint8)
    out = preprocess_images(images)
    assert out.shape == (2, 784)
    assert out.dtype == np.float32
    assert np.allclose(out, 1.0)


def test_stratified_split_keeps_class_balance():
    y = np.repeat(np.arange(10), 100)  # 100 of each digit
    train_idx, val_idx = DataTransformation._stratified_split(y, val_size=200, seed=0)
    assert len(val_idx) == 200 and len(train_idx) == 800
    assert set(train_idx).isdisjoint(val_idx)
    assert (np.bincount(y[val_idx]) == 20).all()

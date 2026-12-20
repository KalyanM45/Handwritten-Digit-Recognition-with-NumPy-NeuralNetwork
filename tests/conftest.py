import numpy as np
import pytest

from digit_recognizer.nn import Sequential


@pytest.fixture
def tiny_model() -> Sequential:
    return Sequential.build_mlp(input_size=784, hidden_layers=[16], num_classes=10, seed=0)


@pytest.fixture
def saved_model_path(tmp_path, tiny_model):
    path = tmp_path / "model.npz"
    tiny_model.save(path)
    return path


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)

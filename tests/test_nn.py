import numpy as np
import pytest

from digit_recognizer.nn import SGD, Adam, Dense, Dropout, Sequential, SoftmaxCrossEntropy, softmax
from digit_recognizer.nn.gradcheck import run_default_check


@pytest.mark.parametrize("activation", ["relu", "sigmoid", "tanh"])
def test_backprop_matches_numerical_gradients(activation):
    errors = run_default_check(activation)
    assert max(errors.values()) < 1e-6, errors


def test_softmax_rows_sum_to_one_and_handle_large_values():
    probs = softmax(np.array([[1000.0, 1000.0], [1.0, 2.0]]))
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.allclose(probs[0], [0.5, 0.5])


def test_dropout_only_active_in_training():
    layer = Dropout(0.5, rng=np.random.default_rng(0))
    x = np.ones((100, 50), dtype=np.float32)
    layer.training = True
    out = layer.forward(x)
    assert (out == 0).any()
    assert abs(out.mean() - 1.0) < 0.1        # inverted dropout keeps the expected value
    layer.training = False
    assert np.array_equal(layer.forward(x), x)


def test_invalid_layer_arguments():
    with pytest.raises(ValueError):
        Dense(0, 10)
    with pytest.raises(ValueError):
        Dropout(1.0)
    with pytest.raises(ValueError):
        Sequential.build_mlp(784, [16], 10, activation="swish")


def test_save_and_load_give_identical_predictions(tmp_path, tiny_model, rng):
    x = rng.random((5, 784)).astype(np.float32)
    path = tmp_path / "model.npz"
    tiny_model.save(path)
    loaded = Sequential.load(path)
    assert np.allclose(tiny_model.predict_proba(x), loaded.predict_proba(x))
    assert loaded.architecture() == tiny_model.architecture()


def test_set_weights_rejects_wrong_shapes(tiny_model):
    weights = tiny_model.get_weights()
    weights[0]["W"] = np.zeros((3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        tiny_model.set_weights(weights)


@pytest.mark.parametrize("make_optimizer", [
    lambda m: SGD(m, learning_rate=0.1, momentum=0.9),
    lambda m: Adam(m, learning_rate=0.01),
])
def test_optimizers_reduce_loss(make_optimizer, rng):
    x = rng.standard_normal((64, 10)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.int64)        # simple learnable rule
    model = Sequential.build_mlp(10, [16], 2, seed=0)
    optimizer, loss_fn = make_optimizer(model), SoftmaxCrossEntropy()

    first = loss_fn.forward(model.forward(x), y)
    for _ in range(50):
        loss_fn.forward(model.forward(x), y)
        model.backward(loss_fn.backward())
        optimizer.step()
    assert loss_fn.forward(model.forward(x), y) < first * 0.5

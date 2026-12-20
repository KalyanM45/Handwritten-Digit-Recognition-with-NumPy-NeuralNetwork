"""
Numerical gradient checking.

For each parameter w, compare backprop's gradient with the centered difference

    dL/dw  ~=  ( L(w + eps) - L(w - eps) ) / (2 * eps)

relative_error = |analytic - numeric| / max(|analytic| + |numeric|, tiny)
Rule of thumb:  < 1e-7 great,  ~1e-5 suspicious,  > 1e-3 a bug.

Use float64 and a network without dropout (dropout is random, so two forward
passes would not give comparable losses).
"""

import numpy as np

from digit_recognizer.nn.layers import Dropout
from digit_recognizer.nn.losses import SoftmaxCrossEntropy
from digit_recognizer.nn.network import Sequential


def check_gradients(model: Sequential, x: np.ndarray, y: np.ndarray,
                    eps: float = 1e-5) -> dict[str, float]:
    """Return the max relative error for every parameter, keyed 'layer{i}.{name}'."""
    if any(isinstance(layer, Dropout) and layer.p > 0 for layer in model.layers):
        raise ValueError("Gradient checking needs a model without dropout")

    loss_fn = SoftmaxCrossEntropy()

    def loss() -> float:
        return loss_fn.forward(model.forward(x), y)

    # Analytic gradients from backprop
    loss()
    model.backward(loss_fn.backward())
    analytic = {(i, n): layer.grads[n].copy()
                for i, layer in enumerate(model.layers) for n in layer.params}

    errors = {}
    for (i, name), grad in analytic.items():
        param = model.layers[i].params[name]
        numeric = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            plus = loss()
            param[idx] = original - eps
            minus = loss()
            param[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)

        rel = np.abs(grad - numeric) / np.maximum(np.abs(grad) + np.abs(numeric), 1e-12)
        errors[f"layer{i}.{name}"] = float(rel.max())
    return errors


def run_default_check(activation: str = "relu", seed: int = 0) -> dict[str, float]:
    """Check a tiny float64 network on random data."""
    rng = np.random.default_rng(seed)
    model = Sequential.build_mlp(input_size=6, hidden_layers=[5, 4], num_classes=3,
                                 activation=activation, dropout=0.0, seed=seed)
    for layer in model.layers:
        for name in layer.params:
            layer.params[name] = layer.params[name].astype(np.float64)
        # Biases start at exactly 0. Then a sample whose earlier ReLUs are all off gives a
        # pre-activation of exactly 0.0 - ReLU's kink, where no derivative exists and the
        # numerical check disagrees with backprop for a reason that is not a bug.
        # Small random biases keep every input away from the kink.
        if "b" in layer.params:
            layer.params["b"] = rng.uniform(0.05, 0.2, size=layer.params["b"].shape)
    x = rng.standard_normal((8, 6))
    y = rng.integers(0, 3, size=8)
    return check_gradients(model, x, y)

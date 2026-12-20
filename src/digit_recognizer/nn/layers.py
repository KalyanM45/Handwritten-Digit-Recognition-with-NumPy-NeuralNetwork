"""
Layers.

Every layer follows the same contract (like PyTorch's nn.Module):

    forward(x)            -> output          (caches what backward needs)
    backward(grad_output) -> grad_input      (and fills self.grads for its params)

`grad_output` is dL/d(output of this layer). The layer returns dL/d(input),
which becomes the grad_output of the layer before it. That's backpropagation:
the chain rule applied one layer at a time, from the loss back to the input.
"""

from abc import ABC, abstractmethod

import numpy as np


class Layer(ABC):
    """Base class for all layers."""

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}   # learnable weights
        self.grads: dict[str, np.ndarray] = {}    # their gradients, same shapes
        self.training: bool = True                # some layers (Dropout) behave differently

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray: ...

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray: ...

    def get_config(self) -> dict:
        """Constructor arguments, so the layer can be rebuilt when loading a model."""
        return {}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v}" for k, v in self.get_config().items())
        return f"{type(self).__name__}({args})"


class Dense(Layer):
    """
    Fully connected layer:  y = x @ W + b

    Shapes: x (N, in), W (in, out), b (out,), y (N, out)
    """

    def __init__(self, in_features: int, out_features: int, init: str = "he",
                 rng: np.random.Generator | None = None, dtype=np.float32) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(f"Dense sizes must be positive, got ({in_features}, {out_features})")
        rng = rng or np.random.default_rng()

        # He init (for ReLU): Var(W) = 2 / fan_in
        # Xavier init (for sigmoid/tanh): Var(W) = 1 / fan_in
        if init == "he":
            std = np.sqrt(2.0 / in_features)
        elif init == "xavier":
            std = np.sqrt(1.0 / in_features)
        else:
            raise ValueError(f"Unknown init '{init}', use 'he' or 'xavier'")

        self.in_features, self.out_features, self.init = in_features, out_features, init
        self.params["W"] = (rng.standard_normal((in_features, out_features)) * std).astype(dtype)
        self.params["b"] = np.zeros(out_features, dtype=dtype)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # y = x W + b
        # dL/dW = x^T . dL/dy      dL/db = sum over batch of dL/dy      dL/dx = dL/dy . W^T
        self.grads["W"] = self._x.T @ grad_output
        self.grads["b"] = grad_output.sum(axis=0)
        return grad_output @ self.params["W"].T

    def get_config(self) -> dict:
        return {"in_features": self.in_features, "out_features": self.out_features, "init": self.init}


class ReLU(Layer):
    """ReLU(x) = max(0, x). Derivative: 1 where x > 0, else 0."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self._mask


class Sigmoid(Layer):
    """sigmoid(x) = 1 / (1 + e^-x). Derivative: s * (1 - s)."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = 1.0 / (1.0 + np.exp(-x))
        return self._out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * self._out * (1.0 - self._out)


class Tanh(Layer):
    """tanh(x). Derivative: 1 - tanh(x)^2."""

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = np.tanh(x)
        return self._out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * (1.0 - self._out ** 2)


class Dropout(Layer):
    """
    Inverted dropout: during training, zero each value with probability p and scale
    the survivors by 1/(1-p) so the expected value is unchanged. At inference it does nothing.
    """

    def __init__(self, p: float = 0.5, rng: np.random.Generator | None = None) -> None:
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"Dropout p must be in [0, 1), got {p}")
        self.p = p
        self.rng = rng or np.random.default_rng()

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        self._mask = (self.rng.random(x.shape) >= self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output if self._mask is None else grad_output * self._mask

    def get_config(self) -> dict:
        return {"p": self.p}


# Name -> class, used to rebuild a network from a saved architecture
LAYER_REGISTRY: dict[str, type[Layer]] = {
    cls.__name__: cls for cls in (Dense, ReLU, Sigmoid, Tanh, Dropout)
}

ACTIVATIONS: dict[str, type[Layer]] = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}

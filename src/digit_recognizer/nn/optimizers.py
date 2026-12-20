"""
Optimizers: use the gradients computed by backprop to update the weights.

All updates are done in place on the arrays inside each layer's `params`.
"""

from abc import ABC, abstractmethod

import numpy as np

from digit_recognizer.nn.network import Sequential


class Optimizer(ABC):
    def __init__(self, model: Sequential, learning_rate: float, weight_decay: float = 0.0) -> None:
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}")
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

    def _gradient(self, name: str, param: np.ndarray, grad: np.ndarray) -> np.ndarray:
        # L2 regularization adds (weight_decay/2)*||W||^2 to the loss, whose gradient
        # is weight_decay * W. By convention it is applied to weights, not biases.
        if self.weight_decay and name == "W":
            return grad + self.weight_decay * param
        return grad

    def _parameters(self):
        """Yield (key, name, param, grad) for every learnable array in the model."""
        for i, layer in enumerate(self.model.layers):
            for name, param in layer.params.items():
                yield (i, name), name, param, layer.grads[name]

    @abstractmethod
    def step(self) -> None: ...


class SGD(Optimizer):
    """
    Stochastic gradient descent, optionally with momentum.

        v = momentum * v - lr * grad
        W = W + v

    Momentum keeps a running "velocity", which smooths noisy mini-batch gradients
    and speeds up progress along consistent directions.
    """

    def __init__(self, model: Sequential, learning_rate: float = 0.01,
                 momentum: float = 0.0, weight_decay: float = 0.0) -> None:
        super().__init__(model, learning_rate, weight_decay)
        self.momentum = momentum
        self.velocity: dict = {}

    def step(self) -> None:
        for key, name, param, grad in self._parameters():
            grad = self._gradient(name, param, grad)
            if self.momentum:
                v = self.velocity.setdefault(key, np.zeros_like(param))
                v *= self.momentum
                v -= self.learning_rate * grad
                param += v
            else:
                param -= self.learning_rate * grad


class Adam(Optimizer):
    """
    Adam: momentum (1st moment) + per-parameter adaptive step size (2nd moment).

        m = b1*m + (1-b1)*g           v = b2*v + (1-b2)*g^2
        m_hat = m/(1-b1^t)            v_hat = v/(1-b2^t)        (bias correction)
        W = W - lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, model: Sequential, learning_rate: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8, weight_decay: float = 0.0) -> None:
        super().__init__(model, learning_rate, weight_decay)
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m: dict = {}
        self.v: dict = {}
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for key, name, param, grad in self._parameters():
            grad = self._gradient(name, param, grad)
            m = self.m.setdefault(key, np.zeros_like(param))
            v = self.v.setdefault(key, np.zeros_like(param))
            m[:] = self.beta1 * m + (1 - self.beta1) * grad
            v[:] = self.beta2 * v + (1 - self.beta2) * grad ** 2
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            param -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


def build_optimizer(name: str, model: Sequential, learning_rate: float,
                    momentum: float = 0.0, weight_decay: float = 0.0) -> Optimizer:
    """Factory: create an optimizer from its name (see TrainingSettings in config/settings.py)."""
    name = name.lower()
    if name == "sgd":
        return SGD(model, learning_rate, momentum=momentum, weight_decay=weight_decay)
    if name == "adam":
        return Adam(model, learning_rate, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer '{name}', use 'sgd' or 'adam'")

"""Loss functions."""

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Turn raw scores into probabilities that sum to 1 per row."""
    # Subtracting the row max doesn't change the result but prevents exp() overflow
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


class SoftmaxCrossEntropy:
    """
    Softmax followed by cross-entropy, combined into one step.

        loss = -(1/N) * sum_i log(softmax(logits)_i[y_i])

    Combining them gives a very simple gradient w.r.t. the logits:

        dL/dlogits = (softmax(logits) - one_hot(y)) / N
    """

    EPS = 1e-12  # avoids log(0)

    def forward(self, logits: np.ndarray, y: np.ndarray) -> float:
        if logits.shape[0] != y.shape[0]:
            raise ValueError(f"Batch size mismatch: logits {logits.shape[0]}, labels {y.shape[0]}")
        self._probs = softmax(logits)
        self._y = y
        n = y.shape[0]
        correct = self._probs[np.arange(n), y]
        return float(-np.mean(np.log(correct + self.EPS)))

    def backward(self) -> np.ndarray:
        n = self._y.shape[0]
        grad = self._probs.copy()
        grad[np.arange(n), self._y] -= 1.0
        return grad / n

    @property
    def probs(self) -> np.ndarray:
        """Probabilities from the last forward pass (handy for accuracy)."""
        return self._probs

"""
Sequential network: a list of layers applied one after another.

Saving format (.npz):
    "architecture"      JSON string: [{"type": "Dense", "config": {...}}, ...]
    "layer{i}.{name}"   one array per learnable parameter
"""

import json
from pathlib import Path

import numpy as np

from digit_recognizer.nn.layers import ACTIVATIONS, LAYER_REGISTRY, Dense, Dropout, Layer
from digit_recognizer.nn.losses import softmax


class Sequential:
    def __init__(self, layers: list[Layer]) -> None:
        if not layers:
            raise ValueError("Sequential needs at least one layer")
        self.layers = layers

    # ----- building -------------------------------------------------------
    @classmethod
    def build_mlp(cls, input_size: int, hidden_layers: list[int], num_classes: int,
                  activation: str = "relu", dropout: float = 0.0, seed: int | None = None) -> "Sequential":
        """
        Build a multi-layer perceptron:
            [Dense -> Activation -> (Dropout)] x len(hidden_layers) -> Dense(num_classes)
        The last layer outputs raw scores (logits); softmax is applied by the loss.
        """
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation '{activation}', choose from {list(ACTIVATIONS)}")
        rng = np.random.default_rng(seed)
        init = "he" if activation == "relu" else "xavier"

        layers: list[Layer] = []
        prev = input_size
        for width in hidden_layers:
            layers.append(Dense(prev, width, init=init, rng=rng))
            layers.append(ACTIVATIONS[activation]())
            if dropout > 0:
                layers.append(Dropout(dropout, rng=rng))
            prev = width
        layers.append(Dense(prev, num_classes, init="xavier", rng=rng))
        return cls(layers)

    # ----- modes ---------------------------------------------------------
    def train(self) -> None:
        for layer in self.layers:
            layer.training = True

    def eval(self) -> None:
        for layer in self.layers:
            layer.training = False

    # ----- forward / backward -------------------------------------------
    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x  # logits

    def backward(self, grad: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    # ----- inference -----------------------------------------------------
    def predict_proba(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        """Class probabilities, computed in batches with dropout turned off."""
        was_training = any(layer.training for layer in self.layers)
        self.eval()
        try:
            out = [softmax(self.forward(x[i:i + batch_size])) for i in range(0, len(x), batch_size)]
        finally:
            if was_training:
                self.train()
        return np.concatenate(out, axis=0)

    def predict(self, x: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        return self.predict_proba(x, batch_size).argmax(axis=1)

    # ----- weights -------------------------------------------------------
    def get_weights(self) -> list[dict[str, np.ndarray]]:
        """Copy of every layer's parameters (used by early stopping)."""
        return [{k: v.copy() for k, v in layer.params.items()} for layer in self.layers]

    def set_weights(self, weights: list[dict[str, np.ndarray]]) -> None:
        if len(weights) != len(self.layers):
            raise ValueError(f"Expected weights for {len(self.layers)} layers, got {len(weights)}")
        for layer, params in zip(self.layers, weights, strict=True):
            for name, value in params.items():
                if layer.params[name].shape != value.shape:
                    raise ValueError(f"Shape mismatch for {layer}.{name}: "
                                     f"{layer.params[name].shape} vs {value.shape}")
                layer.params[name][...] = value

    @property
    def num_parameters(self) -> int:
        return sum(p.size for layer in self.layers for p in layer.params.values())

    @property
    def input_size(self) -> int:
        first_dense = next(layer for layer in self.layers if isinstance(layer, Dense))
        return first_dense.in_features

    # ----- persistence ---------------------------------------------------
    def architecture(self) -> list[dict]:
        return [{"type": type(layer).__name__, "config": layer.get_config()} for layer in self.layers]

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            f"layer{i}.{name}": value
            for i, layer in enumerate(self.layers)
            for name, value in layer.params.items()
        }
        np.savez_compressed(path, architecture=np.array(json.dumps(self.architecture())), **arrays)

    @classmethod
    def load(cls, path: Path) -> "Sequential":
        with np.load(path, allow_pickle=False) as data:
            architecture = json.loads(str(data["architecture"]))
            layers = []
            for spec in architecture:
                layer_cls = LAYER_REGISTRY.get(spec["type"])
                if layer_cls is None:
                    raise ValueError(f"Unknown layer type in saved model: {spec['type']}")
                layers.append(layer_cls(**spec["config"]))
            model = cls(layers)
            for i, layer in enumerate(model.layers):
                for name in layer.params:
                    layer.params[name][...] = data[f"layer{i}.{name}"]
        model.eval()
        return model

    def summary(self) -> str:
        lines = [f"  {i:>2}. {layer}" for i, layer in enumerate(self.layers)]
        lines.append(f"  Total parameters: {self.num_parameters:,}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Sequential(\n{self.summary()}\n)"

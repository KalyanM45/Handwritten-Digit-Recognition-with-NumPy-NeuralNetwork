"""
A small neural-network library written with NumPy only.

    layers.py      Layer base class + Dense, ReLU, Sigmoid, Tanh, Dropout
    losses.py      SoftmaxCrossEntropy
    optimizers.py  SGD (with momentum), Adam
    network.py     Sequential: stacks layers, runs forward/backward, saves/loads
    gradcheck.py   numerical gradient checking

The design mirrors PyTorch (nn.Module, optim.SGD, ...) so moving to PyTorch later
feels familiar.
"""

from digit_recognizer.nn.layers import Dense, Dropout, Layer, ReLU, Sigmoid, Tanh
from digit_recognizer.nn.losses import SoftmaxCrossEntropy, softmax
from digit_recognizer.nn.network import Sequential
from digit_recognizer.nn.optimizers import SGD, Adam, Optimizer, build_optimizer

__all__ = [
    "Layer", "Dense", "ReLU", "Sigmoid", "Tanh", "Dropout",
    "SoftmaxCrossEntropy", "softmax",
    "Sequential",
    "Optimizer", "SGD", "Adam", "build_optimizer",
]

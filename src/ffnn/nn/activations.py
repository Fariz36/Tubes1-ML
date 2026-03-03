"""
Activation placeholders and registry.
list of activations:
- "linear"
- "relu"
- "sigmoid"
- "tanh"
- "softmax"
- "leaky_relu"
- "elu"
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from ..types import ActivationName
import numpy as np


def _to_float_array(z: np.ndarray) -> np.ndarray:
    """helper for converting input to float array and prevent unnecessary copying"""
    z_arr = np.asarray(z)
    dtype = np.result_type(z_arr.dtype, np.float32)
    return z_arr.astype(dtype, copy=False)


class BaseActivation(ABC):
    name: str

    @abstractmethod
    def forward(self, z: np.ndarray) -> np.ndarray:
        """Compute activation output."""

    @abstractmethod
    def derivative(self, z: np.ndarray) -> np.ndarray:
        """Compute first derivative wrt pre-activation input."""


class Linear(BaseActivation):
    name = "linear"

    def forward(self, z: np.ndarray) -> np.ndarray:
        # linear, what do we expect
        return _to_float_array(z)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        # intinya jadi array isinya 1 1 1 1 1 1 1 1 1 sesuai shape z
        z_arr = _to_float_array(z)
        return np.ones_like(z_arr)


class ReLU(BaseActivation):
    name = "relu"

    def forward(self, z: np.ndarray) -> np.ndarray:
        # z = max(0, z)
        z_arr = _to_float_array(z)
        return np.maximum(z_arr, 0.0)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        # ngikut spek, piece-wise derivative: 1 untuk z > 0, 0 untuk z <= 0
        z_arr = _to_float_array(z)
        return (z_arr > 0.0).astype(z_arr.dtype, copy=False)


class Sigmoid(BaseActivation):
    name = "sigmoid"

    def forward(self, z: np.ndarray) -> np.ndarray:
        # Sigmoid = 1 / (1 + exp(-z))
        z_arr = _to_float_array(z)

        out = np.empty_like(z_arr)
        pos_mask = z_arr >= 0.0
        neg_mask = ~pos_mask

        # ???? 
        # fuck this  
        # kena issues kalau z nya negatif gede bisa overflow. 
        # aneh banget padahal python harusnya kan bisa handle big float
        # ???
        out[pos_mask] = 1.0 / (1.0 + np.exp(-z_arr[pos_mask]))
        exp_z = np.exp(z_arr[neg_mask])
        out[neg_mask] = exp_z / (1.0 + exp_z)
        return out

    def derivative(self, z: np.ndarray) -> np.ndarray:
        # terimakasih spesifikasi, malas derivative manual
        # d(sigmoid)/dz = sigmoid(z) * (1 - sigmoid(z))
        sig = self.forward(z)
        return sig * (1.0 - sig)


class Tanh(BaseActivation):
    name = "tanh"

    def forward(self, z: np.ndarray) -> np.ndarray:
        # numpy udah punya tanh :v
        z_arr = _to_float_array(z)
        return np.tanh(z_arr)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        # masih inget dulu derivative tanh dari sini : http://ronny.rest/blog/post_2017_08_16_tanh/ 
        t = self.forward(z)
        return 1.0 - (t * t)


class Softmax(BaseActivation):
    name = "softmax"

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_arr = _to_float_array(z)
        shifted = z_arr - np.max(z_arr, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)
        return exp_shifted / np.sum(exp_shifted, axis=-1, keepdims=True)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "Softmax derivative should not be used directly. "
            "Use SoftmaxCrossEntropyLoss instead."
        )

class LeakyReLU(BaseActivation):
    name = "leaky_relu"
    # https://www.geeksforgeeks.org/machine-learning/leaky-relu-activation-function-in-deep-learning/

    def __init__(self, negative_slope: float = 0.01) -> None:
        self.negative_slope = negative_slope

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_arr = _to_float_array(z)
        return np.where(z_arr > 0.0, z_arr, self.negative_slope * z_arr)

    def derivative(self, z: np.ndarray) -> np.ndarray:
        z_arr = _to_float_array(z)
        grad = np.full_like(z_arr, self.negative_slope)
        grad[z_arr > 0.0] = 1.0
        return grad


class ELU(BaseActivation):
    name = "elu"
    # https://www.geeksforgeeks.org/deep-learning/elu-activation-function-in-neural-network/

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def forward(self, z: np.ndarray) -> np.ndarray:
        z_arr = _to_float_array(z)
        out = z_arr.copy()
        neg_mask = z_arr < 0.0
        out[neg_mask] = self.alpha * (np.exp(z_arr[neg_mask]) - 1.0)
        return out

    def derivative(self, z: np.ndarray) -> np.ndarray:
        z_arr = _to_float_array(z)
        grad = np.ones_like(z_arr)
        neg_mask = z_arr < 0.0
        grad[neg_mask] = self.alpha * np.exp(z_arr[neg_mask])
        return grad


LIST_OF_ACTIVATION_FUNCTION: dict[str, type[BaseActivation]] = {
    "linear": Linear,
    "relu": ReLU,
    "sigmoid": Sigmoid,
    "tanh": Tanh,
    "softmax": Softmax,
    "leaky_relu": LeakyReLU,
    "elu": ELU,
}


def get_activation(name: ActivationName) -> BaseActivation:
    if name not in LIST_OF_ACTIVATION_FUNCTION:
        raise ValueError(f"Unknown activation: {name}")
    return LIST_OF_ACTIVATION_FUNCTION[name]()

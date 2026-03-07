"""
layer implementation.

usage nya harusnya gini aja 
layer = DenseLayer(in_features=4, out_features=3, use_bias=True)
layer.initialize()
x = np.random.randn(8, 4).astype(np.float32)  # batch=8
z = layer.forward(x)
grad_out = np.random.randn(8, 3).astype(np.float32)
grad_in = layer.backward(grad_out)

"""

from __future__ import annotations

from ..core.module import Module
from ..core.parameter import Parameter
from ..init.strategies import BaseInitializer, UniformInitializer, ZeroInitializer
import numpy as np



class DenseLayer(Module):
    def __init__(self, in_features: int, out_features: int, use_bias: bool = True) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive integers")

        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias

        self.weight: Parameter | None = None
        self.bias: Parameter | None = None

        self._cached_input: np.ndarray | None = None
        self._cached_preact: np.ndarray | None = None

    def initialize(
        self,
        initializer: BaseInitializer | None = None,
        bias_initializer: BaseInitializer | None = None,
    ) -> None:
        """
        Allocate and initialize layer parameters.

        Defaults:
        - weight: Uniform(-0.1, 0.1)
        - bias: zeros
        """
        initializer = initializer or UniformInitializer(lower=-0.1, upper=0.1)
        bias_initializer = bias_initializer or ZeroInitializer()

        w = initializer((self.in_features, self.out_features))
        self.weight = Parameter(data=w)

        if self.use_bias:
            b = bias_initializer((self.out_features,))
            self.bias = Parameter(data=b)
        else:
            self.bias = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        if self.weight is None:
            raise RuntimeError("DenseLayer is not initialized. Call initialize() first.")

        x_arr = np.asarray(x, dtype=self.weight.data.dtype)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.ndim != 2:
            raise ValueError(f"x must be 1D or 2D, got shape {x_arr.shape}")
        if x_arr.shape[1] != self.in_features:
            raise ValueError(
                f"x feature dimension mismatch, expected {self.in_features}, got {x_arr.shape[1]}"
            )

        # Cache for backward pass.
        self._cached_input = x_arr
        z = x_arr @ self.weight.data
        if self.use_bias:
            if self.bias is None:
                raise RuntimeError("use_bias=True but bias parameter is missing")
            z += self.bias.data

        self._cached_preact = z
        return z

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # usage nya bakal nerima params dari model.backward(), yang mana model.backward ini nerima params dari loss.backward()
        if self.weight is None:
            raise RuntimeError("DenseLayer is not initialized. Call initialize() first.")
        if self._cached_input is None:
            raise RuntimeError("forward() must be called before backward().")

        grad_out = np.asarray(grad_output, dtype=self.weight.data.dtype)
        if grad_out.ndim == 1:
            # Sama seperti forward: single sample grad -> batch size = 1.
            grad_out = grad_out.reshape(1, -1)
        if grad_out.ndim != 2:
            raise ValueError(f"grad_output must be 1D or 2D, got shape {grad_out.shape}")

        x_arr = self._cached_input
        batch_size = x_arr.shape[0]
        if grad_out.shape != (batch_size, self.out_features):
            raise ValueError(
                "grad_output shape mismatch, expected "
                f"({batch_size}, {self.out_features}), got {grad_out.shape}"
            )

        # dW = X^T @ dZ
        # db = sum(dZ) over batch
        # dX = dZ @ W^T
        d_w = x_arr.T @ grad_out
        d_x = grad_out @ self.weight.data.T
        self.weight.set_grad(d_w)

        if self.use_bias:
            if self.bias is None:
                raise RuntimeError("use_bias=True but bias parameter is missing")
            d_b = np.sum(grad_out, axis=0)
            self.bias.set_grad(d_b)

        return d_x

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        if self.weight is not None:
            params.append(self.weight)
        if self.use_bias and self.bias is not None:
            params.append(self.bias)
        return params

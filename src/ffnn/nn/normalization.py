"""
Well, under the hood (contoh aja):

norm = RMSNorm(normalized_shape=4, eps=1e-8, elementwise_affine=True)
norm.initialize()
x = np.random.randn(8, 4).astype(np.float32)
y = norm.forward(x)
grad_out = np.random.randn(8, 4).astype(np.float32)
grad_in = norm.backward(grad_out)

harusnya usagenya begini (contoh):
cfg = ModelConfig(
    layer_sizes=[4, 8, 3],
    activations=["relu", "softmax"],
    loss="categorical_cross_entropy",
    use_rmsnorm=True,
    rmsnorm_eps=1e-8,
    use_autodiff=False,
)
"""

from __future__ import annotations
from ..core.module import Module
from ..core.parameter import Parameter
import numpy as np


class RMSNorm(Module):
    def __init__(
        self,
        normalized_shape: int | tuple[int, ...] | list[int],
        eps: float | None = None,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()

        if isinstance(normalized_shape, int):
            if normalized_shape <= 0:
                raise ValueError("normalized_shape must be positive")
            norm_shape = (normalized_shape,)
        else:
            if len(normalized_shape) == 0:
                raise ValueError("normalized_shape must not be empty")
            
            norm_shape = tuple(int(v) for v in normalized_shape)
            if any(v <= 0 for v in norm_shape):
                raise ValueError("all normalized_shape dimensions must be positive")

        if eps is not None and eps <= 0.0:
            raise ValueError("eps must be > 0 when provided")

        self.normalized_shape = norm_shape
        self.features = int(np.prod(norm_shape))
        self._norm_ndim = len(norm_shape)
        self._norm_axes = tuple(range(-self._norm_ndim, 0))
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        self.scale: Parameter | None = None
        self._cached_input: np.ndarray | None = None
        self._cached_inv_rms: np.ndarray | None = None

    def initialize(self) -> None:
        if self.elementwise_affine:
            self.scale = Parameter(data=np.ones(self.normalized_shape, dtype=np.float32))
        else:
            self.scale = None

    def _resolve_eps(self, dtype: np.dtype) -> float:
        if self.eps is None:
            return float(np.finfo(dtype).eps)
        return float(self.eps)

    def forward(self, x: np.ndarray) -> np.ndarray:
        #https://arxiv.org/pdf/1910.07467 section 4.1

        if self.elementwise_affine and self.scale is None:
            raise RuntimeError("RMSNorm is not initialized. Call initialize() first.")

        dtype = self.scale.data.dtype if self.scale is not None else np.float32
        x_arr = np.asarray(x, dtype=dtype)
        if x_arr.ndim < self._norm_ndim:
            raise ValueError(f"x must have at least as many dimensions as normalized_shape, got shape {x_arr.shape} and normalized_shape={self.normalized_shape}")
        if tuple(x_arr.shape[-self._norm_ndim :]) != self.normalized_shape:
            raise ValueError(f"x trailing dimensions mismatch, expected {self.normalized_shape}, got {tuple(x_arr.shape[-self._norm_ndim :])}")

        # RMSNorm: x / sqrt(mean(x^2) + eps), https://arxiv.org/pdf/1910.07467
        eps_val = self._resolve_eps(x_arr.dtype)
        mean_square = np.mean(x_arr * x_arr, axis=self._norm_axes, keepdims=True)
        inv_rms = 1.0 / np.sqrt(mean_square + eps_val)
        y = x_arr * inv_rms

        # ini misal ada affine scaling per elemen normalized_shape.
        if self.scale is not None:
            y = y * self.scale.data

        self._cached_input = x_arr
        self._cached_inv_rms = inv_rms
        return y

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        # https://arxiv.org/pdf/1910.07467 section 4.2

        if self.elementwise_affine and self.scale is None:
            raise RuntimeError("RMSNorm is not initialized. Call initialize() first.")
        if self._cached_input is None or self._cached_inv_rms is None:
            raise RuntimeError("forward() must be called before backward().")

        dtype = self.scale.data.dtype if self.scale is not None else np.float32
        grad_out = np.asarray(grad_output, dtype=dtype)
        x_arr = self._cached_input
        inv_rms = self._cached_inv_rms

        if grad_out.shape != x_arr.shape:
            raise ValueError(f"grad_output shape mismatch, expected {x_arr.shape}, got {grad_out.shape}")

        # backward RMSNorm: g = dL/dy * gamma (kalau misal ada affine)
        g = grad_out if self.scale is None else grad_out * self.scale.data
        inner = np.sum(g * x_arr, axis=self._norm_axes, keepdims=True)
        features = float(self.features)
        inv_rms_cubed = inv_rms * inv_rms * inv_rms
        grad_input = g * inv_rms - x_arr * (inner * inv_rms_cubed / features)

        if self.scale is not None:
            normalized = x_arr * inv_rms
            reduce_axes = tuple(range(grad_out.ndim - self._norm_ndim))
            if len(reduce_axes) == 0:
                d_scale = grad_out * normalized
            else:
                d_scale = np.sum(grad_out * normalized, axis=reduce_axes)
            self.scale.set_grad(d_scale)

        return grad_input

    def parameters(self) -> list[Parameter]:
        return [self.scale] if self.scale is not None else []

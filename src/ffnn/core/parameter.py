"""Parameter container"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

# basically nyimpen informasi weight dan/atau bias buat SEMUA neuron di SUATU layer
# misal ada 10 buah neuron di layer, dan tiap neuron punya 128 input, berarti kita butuh weight matrix 128x10
@dataclass(slots=True)
class Parameter:
    data: np.ndarray
    grad: np.ndarray | None = None
    requires_grad: bool = True

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data)
        if not np.issubdtype(self.data.dtype, np.floating):
            self.data = self.data.astype(np.float32, copy=False)

        if self.grad is not None:
            self.grad = np.asarray(self.grad, dtype=self.data.dtype)
            if self.grad.shape != self.data.shape:
                raise ValueError(
                    f"grad shape must match data shape, got {self.grad.shape} and {self.data.shape}"
                )

    def zero_grad(self) -> None:
        if not self.requires_grad:
            self.grad = None
            return

        if self.grad is None:
            self.grad = np.zeros_like(self.data)
            return
        self.grad.fill(0.0)

    @property
    def has_grad(self) -> bool:
        return self.grad is not None

    def set_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return

        grad_arr = np.asarray(grad, dtype=self.data.dtype)
        if grad_arr.shape != self.data.shape:
            raise ValueError(
                f"grad shape must match data shape, got {grad_arr.shape} and {self.data.shape}"
            )
        self.grad = grad_arr.copy()

    def add_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return

        grad_arr = np.asarray(grad, dtype=self.data.dtype)
        if grad_arr.shape != self.data.shape:
            raise ValueError(
                f"grad shape must match data shape, got {grad_arr.shape} and {self.data.shape}"
            )
        if self.grad is None:
            self.grad = grad_arr.copy()
            return
        self.grad += grad_arr

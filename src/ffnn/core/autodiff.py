"""
Autograd (?) Micrograd (?) Autodiff (?)


Tanpa autodiff
   y_pred = model.forward(x_batch)
   loss = model.compute_loss(y_batch, y_pred)
   grad_out = model.loss_function.backward(y_batch, y_pred)  # dL/dy_pred
   model.backward(grad_out)                                  # chain rule -> dW, db
   model.update_weights()

Kalau pakai Autodiff, kurang lebih kayak gini 
harusnya
   x = Tensor(x_np, requires_grad=False)
   w = Tensor(w_np, requires_grad=True)
   b = Tensor(b_np, requires_grad=True)
   logits = x @ w + b
   diff = logits - y_np
   loss = (diff * diff).mean()
   loss.backward()
   # grad tersimpan otomatis di w.grad, b.grad.
   
ty goat https://www.youtube.com/watch?v=VMj-3S1tku0 sangat helpful
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


def _ensure_float_array(data: np.ndarray | float | int) -> np.ndarray:
    arr = np.asarray(data)
    if np.issubdtype(arr.dtype, np.floating):
        return arr
    return arr.astype(np.float32, copy=False)


def _sum_to_shape(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Reduce broadcasted gradient back to the original tensor shape."""
    if grad.shape == shape:
        return grad

    out = grad
    while out.ndim > len(shape):
        out = out.sum(axis=0)

    for axis, size in enumerate(shape):
        if size == 1 and out.shape[axis] != 1:
            out = out.sum(axis=axis, keepdims=True)
    return out.reshape(shape)


def _as_tensor(value: Tensor | np.ndarray | float | int) -> Tensor:
    if isinstance(value, Tensor):
        return value
    return Tensor(_ensure_float_array(value), requires_grad=False)


@dataclass(eq=False)
class Tensor:
    data: np.ndarray
    requires_grad: bool = False
    grad: np.ndarray | None = None
    _backward: Callable[[], None] | None = None
    _parents: tuple["Tensor", ...] = field(default_factory=tuple)

    __array_priority__ = 1000

    def __post_init__(self) -> None:
        self.data = _ensure_float_array(self.data)
        if self.grad is not None:
            self.grad = np.asarray(self.grad, dtype=self.data.dtype)
            if self.grad.shape != self.data.shape:
                raise ValueError(
                    f"grad shape must match data shape, got {self.grad.shape} vs {self.data.shape}"
                )
        if self._backward is None:
            self._backward = lambda: None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        else:
            self.grad.fill(0.0)

    def _accumulate_grad(self, grad: np.ndarray) -> None:
        if not self.requires_grad:
            return
        grad_arr = np.asarray(grad, dtype=self.data.dtype)
        if grad_arr.shape != self.data.shape:
            raise ValueError(
                f"grad shape mismatch, expected {self.data.shape}, got {grad_arr.shape}"
            )
        if self.grad is None:
            self.grad = grad_arr.copy()
        else:
            self.grad += grad_arr

    def backward(self, grad: np.ndarray | None = None) -> None:
        # Untuk output skalar, grad default = 1.
        # Untuk output non-skalar, wajib kirim grad eksternal (umumnya upstream gradient).
        AutodiffEngine().backward(self, grad=grad)

    def __add__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        out = Tensor(
            data=self.data + other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _parents=(self, other_t),
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad, self.shape))
            if other_t.requires_grad:
                other_t._accumulate_grad(_sum_to_shape(out.grad, other_t.shape))

        out._backward = _backward
        return out

    def __radd__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return self + other

    def __sub__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        out = Tensor(
            data=self.data - other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _parents=(self, other_t),
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad, self.shape))
            if other_t.requires_grad:
                other_t._accumulate_grad(_sum_to_shape(-out.grad, other_t.shape))

        out._backward = _backward
        return out

    def __rsub__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        return other_t - self

    def __mul__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        out = Tensor(
            data=self.data * other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _parents=(self, other_t),
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad * other_t.data, self.shape))
            if other_t.requires_grad:
                other_t._accumulate_grad(_sum_to_shape(out.grad * self.data, other_t.shape))

        out._backward = _backward
        return out

    def __rmul__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        return self * other

    def __truediv__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        out = Tensor(
            data=self.data / other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _parents=(self, other_t),
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(_sum_to_shape(out.grad / other_t.data, self.shape))
            if other_t.requires_grad:
                denom = other_t.data * other_t.data
                other_t._accumulate_grad(
                    _sum_to_shape(-(out.grad * self.data) / denom, other_t.shape)
                )

        out._backward = _backward
        return out

    def __rtruediv__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        return other_t / self

    def __neg__(self) -> Tensor:
        out = Tensor(
            data=-self.data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(-out.grad)

        out._backward = _backward
        return out

    def __matmul__(self, other: Tensor | np.ndarray | float | int) -> Tensor:
        other_t = _as_tensor(other)
        out = Tensor(
            data=self.data @ other_t.data,
            requires_grad=self.requires_grad or other_t.requires_grad,
            _parents=(self, other_t),
        )

        def _backward() -> None:
            if out.grad is None:
                return
            if self.requires_grad:
                self._accumulate_grad(out.grad @ other_t.data.T)
            if other_t.requires_grad:
                other_t._accumulate_grad(self.data.T @ out.grad)

        out._backward = _backward
        return out

    @property
    def T(self) -> Tensor:
        out = Tensor(
            data=self.data.T,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad.T)

        out._backward = _backward
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        out = Tensor(
            data=self.data.sum(axis=axis, keepdims=keepdims),
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            grad = out.grad
            if axis is None:
                expanded = np.broadcast_to(grad, self.shape)
            else:
                axes = (axis,) if isinstance(axis, int) else axis
                norm_axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)
                expanded = grad
                if not keepdims:
                    for ax in sorted(norm_axes):
                        expanded = np.expand_dims(expanded, axis=ax)
                expanded = np.broadcast_to(expanded, self.shape)
            self._accumulate_grad(expanded)

        out._backward = _backward
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        if axis is None:
            denom = float(self.data.size)
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            norm_axes = tuple(a if a >= 0 else a + self.data.ndim for a in axes)
            denom = float(np.prod([self.data.shape[a] for a in norm_axes]))
        return self.sum(axis=axis, keepdims=keepdims) / denom

    def exp(self) -> Tensor:
        exp_data = np.exp(self.data)
        out = Tensor(
            data=exp_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad * exp_data)

        out._backward = _backward
        return out

    def log(self) -> Tensor:
        out = Tensor(
            data=np.log(self.data),
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad / self.data)

        out._backward = _backward
        return out

    def tanh(self) -> Tensor:
        tanh_data = np.tanh(self.data)
        out = Tensor(
            data=tanh_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad * (1.0 - tanh_data * tanh_data))

        out._backward = _backward
        return out

    def relu(self) -> Tensor:
        relu_data = np.maximum(self.data, 0.0)
        out = Tensor(
            data=relu_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad * (self.data > 0.0).astype(self.data.dtype))

        out._backward = _backward
        return out

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        out_data = np.where(self.data > 0.0, self.data, negative_slope * self.data)
        out = Tensor(
            data=out_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            local = np.where(self.data > 0.0, 1.0, negative_slope).astype(self.data.dtype)
            self._accumulate_grad(out.grad * local)

        out._backward = _backward
        return out

    def elu(self, alpha: float = 1.0) -> Tensor:
        out_data = np.where(self.data > 0.0, self.data, alpha * (np.exp(self.data) - 1.0))
        out = Tensor(
            data=out_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            local = np.where(self.data > 0.0, 1.0, alpha * np.exp(self.data)).astype(
                self.data.dtype
            )
            self._accumulate_grad(out.grad * local)

        out._backward = _backward
        return out

    def sigmoid(self) -> Tensor:
        out_data = np.empty_like(self.data)
        pos = self.data >= 0.0
        neg = ~pos
        out_data[pos] = 1.0 / (1.0 + np.exp(-self.data[pos]))
        exp_x = np.exp(self.data[neg])
        out_data[neg] = exp_x / (1.0 + exp_x)

        out = Tensor(
            data=out_data,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            self._accumulate_grad(out.grad * out_data * (1.0 - out_data))

        out._backward = _backward
        return out

    def softmax(self, axis: int = -1) -> Tensor:
        shifted = self.data - np.max(self.data, axis=axis, keepdims=True)
        exp_shifted = np.exp(shifted)
        probs = exp_shifted / np.sum(exp_shifted, axis=axis, keepdims=True)
        out = Tensor(
            data=probs,
            requires_grad=self.requires_grad,
            _parents=(self,),
        )

        def _backward() -> None:
            if out.grad is None or not self.requires_grad:
                return
            dot = np.sum(out.grad * probs, axis=axis, keepdims=True)
            self._accumulate_grad(probs * (out.grad - dot))

        out._backward = _backward
        return out


class AutodiffEngine:
    """Utility to run topological backward pass on Tensor graph."""

    def topological_sort(self, output: Tensor) -> list[Tensor]:
        order: list[Tensor] = []
        visited: set[Tensor] = set()

        def build(node: Tensor) -> None:
            if node in visited:
                return
            visited.add(node)
            for parent in node._parents:
                build(parent)
            order.append(node)

        build(output)
        return order

    def backward(self, output: Tensor, grad: np.ndarray | None = None) -> None:
        if grad is None:
            if output.data.size != 1:
                raise ValueError(
                    "grad must be provided when calling backward() on non-scalar output"
                )
            grad_arr = np.ones_like(output.data, dtype=output.data.dtype)
        else:
            grad_arr = np.asarray(grad, dtype=output.data.dtype)
            if grad_arr.shape != output.data.shape:
                raise ValueError(
                    f"grad shape mismatch, expected {output.data.shape}, got {grad_arr.shape}"
                )

        output._accumulate_grad(grad_arr)

        for node in reversed(self.topological_sort(output)):
            if node._backward is not None:
                node._backward()

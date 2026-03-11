"""Adam optimizer placeholder (bonus)."""

from __future__ import annotations

import numpy as np

from .base import Optimizer


class AdamOptimizer(Optimizer):
    def __init__(
        self,
        parameters,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(parameters=parameters, learning_rate=learning_rate)
        if learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if not 0.0 <= beta1 < 1.0:
            raise ValueError("beta1 must be in [0, 1)")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError("beta2 must be in [0, 1)")
        if epsilon <= 0.0:
            raise ValueError("epsilon must be > 0")

        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self._t = 0
        self._m: list[np.ndarray | None] = []
        self._v: list[np.ndarray | None] = []

    def _ensure_state(self) -> None:
        if len(self._m) != len(self.parameters):
            self._m = [None] * len(self.parameters)
            self._v = [None] * len(self.parameters)

        for idx, parameter in enumerate(self.parameters):
            if not parameter.requires_grad:
                self._m[idx] = None
                self._v[idx] = None
                continue

            m = self._m[idx]
            v = self._v[idx]
            if (
                m is None
                or v is None
                or m.shape != parameter.data.shape
                or v.shape != parameter.data.shape
                or m.dtype != parameter.data.dtype
                or v.dtype != parameter.data.dtype
            ):
                self._m[idx] = np.zeros_like(parameter.data)
                self._v[idx] = np.zeros_like(parameter.data)

    def step(self) -> None:
        self._ensure_state()
        self._t += 1

        b1 = self.beta1
        b2 = self.beta2
        one_minus_b1 = 1.0 - b1
        one_minus_b2 = 1.0 - b2
        lr = self.learning_rate
        eps = self.epsilon
        bias_correction1 = 1.0 - (b1**self._t)
        bias_correction2 = 1.0 - (b2**self._t)

        for idx, parameter in enumerate(self.parameters):
            if not parameter.requires_grad or parameter.grad is None:
                continue

            grad = np.asarray(parameter.grad, dtype=parameter.data.dtype)
            if grad.shape != parameter.data.shape:
                raise ValueError(
                    "parameter grad/data shape mismatch: "
                    f"{grad.shape} vs {parameter.data.shape}"
                )

            m = self._m[idx]
            v = self._v[idx]
            if m is None or v is None:
                raise RuntimeError("Adam internal state is not initialized")

            # m_t = beta1 * m_{t-1} + (1-beta1) * g_t
            # v_t = beta2 * v_{t-1} + (1-beta2) * g_t^2
            np.multiply(m, b1, out=m)
            np.add(m, one_minus_b1 * grad, out=m)

            np.multiply(v, b2, out=v)
            np.add(v, one_minus_b2 * np.square(grad), out=v)

            m_hat = m / bias_correction1
            v_hat = v / bias_correction2

            np.subtract(
                parameter.data,
                lr * (m_hat / (np.sqrt(v_hat) + eps)),
                out=parameter.data,
                casting="unsafe",
            )

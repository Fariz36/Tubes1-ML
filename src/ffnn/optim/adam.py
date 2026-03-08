"""Adam optimizer placeholder (bonus)."""

from __future__ import annotations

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
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self._t = 0
        self._m: list = []
        self._v: list = []

    def step(self) -> None:
        raise NotImplementedError

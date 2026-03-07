"""Gradient Descent optimizer placeholder."""

from __future__ import annotations

import numpy as np

from .base import Optimizer


class GradientDescentOptimizer(Optimizer):
    def step(self) -> None:
        for parameter in self.parameters:
            if not parameter.requires_grad or parameter.grad is None:
                continue

            if parameter.grad.shape != parameter.data.shape:
                raise ValueError(
                    "parameter grad/data shape mismatch: "
                    f"{parameter.grad.shape} vs {parameter.data.shape}"
                )

            np.subtract(
                parameter.data,
                self.learning_rate * parameter.grad,
                out=parameter.data,
                casting="unsafe",
            )

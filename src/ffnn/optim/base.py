"""Base optimizer class."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.parameter import Parameter


class Optimizer(ABC):
    def __init__(self, parameters: list[Parameter], learning_rate: float) -> None:
        self.parameters = parameters
        self.learning_rate = learning_rate

    @abstractmethod
    def step(self) -> None:
        """Apply one optimizer update step."""

    def zero_grad(self) -> None:
        for parameter in self.parameters:
            parameter.zero_grad()

"""Base module abstraction used by layers and models."""

from __future__ import annotations
from abc import ABC, abstractmethod
from .parameter import Parameter
import numpy as np

class Module(ABC):
    def __init__(self) -> None:
        self.training = True

    @abstractmethod
    def forward(self, x: np.ndarray) -> np.ndarray:
        """Run forward propagation."""

    @abstractmethod
    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """Run backward propagation."""

    @abstractmethod
    def parameters(self) -> list[Parameter]:
        """Return trainable parameters in the module."""

    def train(self) -> None:
        self.training = True

    def eval(self) -> None:
        self.training = False

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()

"""Normalization placeholders."""

from __future__ import annotations

from ..core.module import Module
from ..core.parameter import Parameter
import numpy as np


class RMSNorm(Module):
    """RMSNorm block placeholder."""

    def __init__(self, features: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale: Parameter | None = None

    def initialize(self) -> None:
        raise NotImplementedError

    def forward(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def parameters(self) -> list[Parameter]:
        return [self.scale] if self.scale is not None else []

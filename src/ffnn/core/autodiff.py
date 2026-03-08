"""Autodiff placeholders for bonus automatic differentiation support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable
import numpy as np

# lumayan copas dari sini https://douglasorr.github.io/2021-11-autodiff/article.html
@dataclass
class Tensor:
    data: np.ndarray
    requires_grad: bool = False
    grad: np.ndarray | None = None
    _backward: Callable[[], None] | None = None
    _parents: tuple["Tensor", ...] = field(default_factory=tuple)

    def backward(self) -> None:
        raise NotImplementedError


class AutodiffEngine:
    """Execution utility for graph creation/topological backward."""

    def topological_sort(self, output: Tensor) -> list[Tensor]:
        raise NotImplementedError

    def backward(self, output: Tensor) -> None:
        raise NotImplementedError

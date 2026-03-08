"""Distribution plotting placeholders."""

from __future__ import annotations


def plot_weight_distribution(model, layers: list[int]) -> None:
    raise NotImplementedError


def plot_gradient_distribution(model, layers: list[int]) -> None:
    raise NotImplementedError

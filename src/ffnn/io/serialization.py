"""Serialization placeholders for save/load."""

from __future__ import annotations

from pathlib import Path


def save_model(model, path: str | Path) -> None:
    raise NotImplementedError


def load_model(path: str | Path):
    raise NotImplementedError

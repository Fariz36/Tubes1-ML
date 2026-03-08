"""Training history structure."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)

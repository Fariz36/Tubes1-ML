"""Trainer placeholder for batching/epoch orchestration."""

from __future__ import annotations

from ..config import TrainingConfig
from .history import TrainingHistory
import numpy as np

class Trainer:
    def __init__(self, config: TrainingConfig) -> None:
        self.config = config

    def fit(self, model, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> TrainingHistory:
        raise NotImplementedError

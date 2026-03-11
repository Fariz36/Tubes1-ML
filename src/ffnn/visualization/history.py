"""Plot helpers for training history curves (loss vs epoch)."""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt

from ..training.history import TrainingHistory


def plot_loss_history(
    history: TrainingHistory,
    *,
    show: bool = True,
    title: str = "Loss vs Epoch",
):
    """Plot train/validation loss curves from TrainingHistory."""
    if history is None:
        raise ValueError("history must not be None")
    if len(history.train_loss) == 0:
        raise ValueError("history.train_loss is empty; run fit() first")

    epochs = np.arange(1, len(history.train_loss) + 1, dtype=np.int32)
    train_loss = np.asarray(history.train_loss, dtype=np.float64)
    val_loss = np.asarray(history.val_loss, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(epochs, train_loss, label="train_loss", linewidth=2.0, color="#1f77b4")

    if val_loss.size > 0 and np.isfinite(val_loss).any():
        ax.plot(epochs, val_loss, label="val_loss", linewidth=2.0, color="#ff7f0e")

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    if show:
        plt.show()
    return fig, ax


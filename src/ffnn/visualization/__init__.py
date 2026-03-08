"""Plot helpers for weight/gradient distribution analysis."""

from .distributions import (
    plot_gradient_distribution,
    plot_weight_distribution,
    render_distribution_frame,
    save_frames_as_gif,
)

__all__ = [
    "plot_weight_distribution",
    "plot_gradient_distribution",
    "render_distribution_frame",
    "save_frames_as_gif",
]

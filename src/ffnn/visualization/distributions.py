"""Distribution plotting helpers for weights and gradients."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from matplotlib import pyplot as plt


DistributionKind = Literal["weight", "gradient"]


def _validate_layers(model, layers: list[int]) -> list[int]:
    if not layers:
        raise ValueError("layers must be a non-empty list of layer indices")
    layer_count = len(model.layers)
    normalized: list[int] = []
    for idx in layers:
        if idx < 0 or idx >= layer_count:
            raise ValueError(f"layer index out of range: {idx} (available: 0..{layer_count-1})")
        normalized.append(int(idx))
    return normalized


def _extract_values(model, layer_idx: int, kind: DistributionKind) -> np.ndarray:
    layer = model.layers[layer_idx]
    if layer.weight is None:
        raise ValueError(f"Layer {layer_idx} has no weight parameter")

    if kind == "weight":
        values = layer.weight.data
    elif kind == "gradient":
        if layer.weight.grad is None:
            raise ValueError(
                f"Layer {layer_idx} has no weight gradient yet. "
                "Run backward() first before plotting gradient distribution."
            )
        values = layer.weight.grad
    else:
        raise ValueError(f"Unsupported distribution kind: {kind}")
    return np.asarray(values).ravel()


def _make_distribution_figure(
    model,
    layers: list[int],
    *,
    kind: DistributionKind,
    bins: int = 40,
    title: str | None = None,
):
    layer_indices = _validate_layers(model, layers)

    fig, axes = plt.subplots(
        nrows=len(layer_indices),
        ncols=1,
        figsize=(8, max(3, 2.8 * len(layer_indices))),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for ax, layer_idx in zip(axes_flat, layer_indices):
        values = _extract_values(model, layer_idx, kind=kind)
        ax.hist(values, bins=bins, alpha=0.8, color="#1f77b4", edgecolor="white")
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)

        mean = float(np.mean(values))
        std = float(np.std(values))
        ax.set_title(f"Layer {layer_idx} ({kind}) | mean={mean:.4e}, std={std:.4e}")
        ax.set_xlabel("Value")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.2)

    if title is None:
        title = f"{kind.capitalize()} Distribution"
    fig.suptitle(title)
    fig.tight_layout()
    return fig, axes_flat


def _figure_to_rgb_array(fig) -> np.ndarray:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, :3].copy()


def render_distribution_frame(
    model,
    layers: list[int],
    *,
    kind: DistributionKind,
    bins: int = 40,
    title: str | None = None,
) -> np.ndarray:
    fig, _ = _make_distribution_figure(model, layers, kind=kind, bins=bins, title=title)
    frame = _figure_to_rgb_array(fig)
    plt.close(fig)
    return frame


def save_frames_as_gif(
    frames: list[np.ndarray],
    path: str | Path,
    *,
    fps: int = 2,
    loop: int = 0,
) -> Path:
    if not frames:
        raise ValueError("Cannot save GIF: frames is empty")
    if fps <= 0:
        raise ValueError("fps must be > 0")

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Saving GIF requires Pillow. Install with: pip install pillow"
        ) from exc

    output = Path(path)
    if output.suffix.lower() != ".gif":
        output = output.with_suffix(".gif")
    output.parent.mkdir(parents=True, exist_ok=True)

    pil_frames = [Image.fromarray(frame) for frame in frames]
    duration_ms = int(round(1000 / fps))
    pil_frames[0].save(
        output,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=loop,
        optimize=False,
    )
    return output


def plot_weight_distribution(
    model,
    layers: list[int],
    *,
    bins: int = 40,
    title: str | None = None,
    show: bool = True,
):
    fig, axes = _make_distribution_figure(
        model,
        layers,
        kind="weight",
        bins=bins,
        title=title,
    )
    if show:
        plt.show()
    return fig, axes


def plot_gradient_distribution(
    model,
    layers: list[int],
    *,
    bins: int = 40,
    title: str | None = None,
    show: bool = True,
):
    fig, axes = _make_distribution_figure(
        model,
        layers,
        kind="gradient",
        bins=bins,
        title=title,
    )
    if show:
        plt.show()
    return fig, axes

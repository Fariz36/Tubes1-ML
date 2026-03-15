"""Serialization placeholders for save/load."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ..config import (
    InitializerConfig,
    ModelConfig,
    OptimizerConfig,
    RegularizationConfig,
)


def _ensure_npz_suffix(path: Path) -> Path:
    if path.suffix == ".npz":
        return path
    if path.suffix:
        return path.with_suffix(path.suffix + ".npz")
    return path.with_suffix(".npz")


def _config_to_dict(config: ModelConfig) -> dict[str, Any]:
    return asdict(config)


def _config_from_dict(config_dict: dict[str, Any]) -> ModelConfig:
    init_cfg = InitializerConfig(**config_dict["initializer"])
    reg_cfg = RegularizationConfig(**config_dict["regularization"])
    opt_cfg = OptimizerConfig(**config_dict["optimizer"])
    return ModelConfig(
        layer_sizes=list(config_dict["layer_sizes"]),
        activations=list(config_dict["activations"]),
        loss=config_dict["loss"],
        initializer=init_cfg,
        regularization=reg_cfg,
        optimizer=opt_cfg,
        use_rmsnorm=bool(config_dict.get("use_rmsnorm", False)),
        rmsnorm_eps=float(config_dict.get("rmsnorm_eps", 1e-8)),
        use_autodiff=bool(config_dict.get("use_autodiff", False)),
    )


def save_model(model, path: str | Path) -> None:
    if not getattr(model, "_is_built", False):
        model.build()

    target_path = _ensure_npz_suffix(Path(path))
    target_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {}
    has_bias: list[bool] = []
    has_rmsnorm: list[bool] = []

    for idx, layer in enumerate(model.layers):
        if layer.weight is None:
            raise RuntimeError(f"Layer {idx} has no weight parameter")
        arrays[f"weight_{idx}"] = np.asarray(layer.weight.data)

        use_bias = bool(layer.use_bias and layer.bias is not None)
        has_bias.append(use_bias)
        if use_bias:
            arrays[f"bias_{idx}"] = np.asarray(layer.bias.data)

        if idx < len(model.normalizations) and model.normalizations[idx] is not None:
            norm = model.normalizations[idx]

            if norm is None or norm.scale is None:
                raise RuntimeError(f"RMSNorm at layer {idx} is not initialized")
            
            arrays[f"rms_scale_{idx}"] = np.asarray(norm.scale.data)
            has_rmsnorm.append(True)
        else:
            has_rmsnorm.append(False)

    metadata = {
        "format": "ffnn_npz_v1",
        "config": _config_to_dict(model.config),
        "layer_count": len(model.layers),
        "has_bias": has_bias,
        "has_rmsnorm": has_rmsnorm,
    }
    arrays["__meta__"] = np.array(json.dumps(metadata))
    np.savez_compressed(target_path, **arrays)


def load_model(path: str | Path):
    source_path = _ensure_npz_suffix(Path(path))
    if not source_path.exists():
        raise FileNotFoundError(f"Model file not found: {source_path}")

    with np.load(source_path, allow_pickle=False) as data:
        if "__meta__" not in data:
            raise ValueError("Invalid model file: missing __meta__")

        metadata = json.loads(str(data["__meta__"].item()))
        if metadata.get("format") != "ffnn_npz_v1":
            raise ValueError(f"Unsupported model format: {metadata.get('format')}")

        config = _config_from_dict(metadata["config"])

        from ..model import FeedForwardNeuralNetwork

        model = FeedForwardNeuralNetwork(config)
        model.build()

        layer_count = int(metadata["layer_count"])
        if layer_count != len(model.layers):
            raise ValueError(
                f"Layer count mismatch: file={layer_count}, model={len(model.layers)}"
            )

        has_bias = list(metadata.get("has_bias", [True] * layer_count))
        if len(has_bias) != layer_count:
            raise ValueError("Invalid metadata: has_bias length mismatch")
        
        has_rmsnorm = list(metadata.get("has_rmsnorm", [False] * layer_count))
        if len(has_rmsnorm) != layer_count:
            raise ValueError("Invalid metadata: has_rmsnorm length mismatch")

        for idx, layer in enumerate(model.layers):
            weight_key = f"weight_{idx}"
            if weight_key not in data:
                raise ValueError(f"Missing weight array for layer {idx}")

            saved_w = np.asarray(data[weight_key], dtype=layer.weight.data.dtype)
            if saved_w.shape != layer.weight.data.shape:
                raise ValueError(
                    f"Weight shape mismatch at layer {idx}: "
                    f"file={saved_w.shape}, expected={layer.weight.data.shape}"
                )
            layer.weight.data[...] = saved_w

            if has_bias[idx]:
                if layer.bias is None:
                    raise ValueError(f"Layer {idx} expects no bias, but file provides bias")
                bias_key = f"bias_{idx}"
                if bias_key not in data:
                    raise ValueError(f"Missing bias array for layer {idx}")
                saved_b = np.asarray(data[bias_key], dtype=layer.bias.data.dtype)
                if saved_b.shape != layer.bias.data.shape:
                    raise ValueError(
                        f"Bias shape mismatch at layer {idx}: "
                        f"file={saved_b.shape}, expected={layer.bias.data.shape}"
                    )
                layer.bias.data[...] = saved_b

            if has_rmsnorm[idx]:
                if idx >= len(model.normalizations) or model.normalizations[idx] is None:
                    raise ValueError(f"Layer {idx} has RMSNorm in file, but model config disables it")
                
                norm = model.normalizations[idx]
                if norm is None or norm.scale is None:
                    raise ValueError(f"RMSNorm at layer {idx} is not initialized")
                
                scale_key = f"rms_scale_{idx}"
                if scale_key not in data:
                    raise ValueError(f"Missing RMSNorm scale array for layer {idx}")
                
                saved_s = np.asarray(data[scale_key], dtype=norm.scale.data.dtype)
                if saved_s.shape != norm.scale.data.shape:
                    raise ValueError(f"RMSNorm scale shape mismatch at layer {idx}: file={saved_s.shape}, expected={norm.scale.data.shape}")
                norm.scale.data[...] = saved_s

    return model

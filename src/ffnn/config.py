"""Configuration dataclasses for model and training setup."""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import ActivationName, InitializerName, LossName, OptimizerName, RegularizationName


@dataclass(slots=True)
class InitializerConfig:
    method: InitializerName = "uniform"
    seed: int | None = None
    lower: float = -0.1
    upper: float = 0.1
    mean: float = 0.0
    variance: float = 1.0
    gain: float = 1.0


@dataclass(slots=True)
class RegularizationConfig:
    kind: RegularizationName = "none"
    lambda_: float = 0.0


@dataclass(slots=True)
class OptimizerConfig:
    name: OptimizerName = "gradient_descent"
    learning_rate: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8


@dataclass(slots=True)
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 100
    verbose: int = 1
    validation_split: float = 0.2
    shuffle: bool = True


@dataclass(slots=True)
class ModelConfig:
    layer_sizes: list[int] = field(default_factory=list)
    activations: list[ActivationName] = field(default_factory=list)
    loss: LossName = "mse"
    initializer: InitializerConfig = field(default_factory=InitializerConfig)
    regularization: RegularizationConfig = field(default_factory=RegularizationConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    use_rmsnorm: bool = False
    rmsnorm_eps: float = 1e-8
    use_autodiff: bool = False

    def __post_init__(self) -> None:
        if self.layer_sizes and self.activations:
            expected = max(len(self.layer_sizes) - 1, 0)
            if len(self.activations) != expected:
                raise ValueError(
                    f"activations length must be {expected} for layer_sizes={self.layer_sizes}"
                )

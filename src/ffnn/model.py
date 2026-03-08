"""Main FFNN class placeholder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ModelConfig, TrainingConfig
from .core.module import Module
from .core.parameter import Parameter
from .init import BaseInitializer, ZeroInitializer, get_initializer
from .losses import BaseLoss, get_loss
from .nn import BaseActivation, DenseLayer, get_activation
from .optim.adam import AdamOptimizer
from .optim.gradient_descent import GradientDescentOptimizer
from .training.history import TrainingHistory


class FeedForwardNeuralNetwork(Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.layers: list[DenseLayer] = []
        self.activations: list[BaseActivation] = []
        self.loss_function: BaseLoss | None = None
        self.optimizer: GradientDescentOptimizer | AdamOptimizer | None = None
        self._cached_preactivations: list[np.ndarray] = []
        self._is_built = False

    def _make_weight_initializer(self) -> BaseInitializer:
        init_cfg = self.config.initializer
        method = init_cfg.method

        if method == "uniform":
            return get_initializer(
                method,
                lower=init_cfg.lower,
                upper=init_cfg.upper,
                seed=init_cfg.seed,
            )
        if method == "normal":
            return get_initializer(
                method,
                mean=init_cfg.mean,
                variance=init_cfg.variance,
                seed=init_cfg.seed,
            )
        if method == "xavier":
            # `XavierInitializer` in current project uses `scale` naming.
            return get_initializer(method, scale=init_cfg.gain, seed=init_cfg.seed)
        if method == "he":
            return get_initializer(method, seed=init_cfg.seed)
        if method == "zero":
            return get_initializer(method)

        # Defensive fallback for future methods.
        return get_initializer(method)

    def _make_bias_initializer(self) -> BaseInitializer:
        init_cfg = self.config.initializer
        method = init_cfg.method
        if method == "uniform":
            return get_initializer(
                method,
                lower=init_cfg.lower,
                upper=init_cfg.upper,
                seed=init_cfg.seed,
            )
        if method == "normal":
            return get_initializer(
                method,
                mean=init_cfg.mean,
                variance=init_cfg.variance,
                seed=init_cfg.seed,
            )
        # Xavier/He are fan-based for matrix weights; keep bias stable at zero.
        return ZeroInitializer()

    def build(self) -> None:
        """Create layer stack/components from config."""
        layer_sizes = self.config.layer_sizes
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output dimensions")

        expected_activations = len(layer_sizes) - 1
        if len(self.config.activations) != expected_activations:
            raise ValueError(
                f"activations length must be {expected_activations}, "
                f"got {len(self.config.activations)}"
            )

        self.layers = []
        self.activations = []
        self._cached_preactivations = []

        weight_initializer = self._make_weight_initializer()
        bias_initializer = self._make_bias_initializer()

        for in_features, out_features, activation_name in zip(
            layer_sizes[:-1], layer_sizes[1:], self.config.activations
        ):
            dense = DenseLayer(in_features=in_features, out_features=out_features, use_bias=True)
            dense.initialize(
                initializer=weight_initializer,
                bias_initializer=bias_initializer,
            )
            self.layers.append(dense)
            self.activations.append(get_activation(activation_name))

        self.loss_function = get_loss(self.config.loss)

        params = self.parameters()
        opt_cfg = self.config.optimizer
        if opt_cfg.name == "gradient_descent":
            self.optimizer = GradientDescentOptimizer(
                parameters=params,
                learning_rate=opt_cfg.learning_rate,
            )
        elif opt_cfg.name == "adam":
            self.optimizer = AdamOptimizer(
                parameters=params,
                learning_rate=opt_cfg.learning_rate,
                beta1=opt_cfg.beta1,
                beta2=opt_cfg.beta2,
                epsilon=opt_cfg.epsilon,
            )
        else:
            raise ValueError(f"Unknown optimizer: {opt_cfg.name}")

        self._is_built = True

    def forward(self, x: np.ndarray) -> np.ndarray:
        if not self._is_built:
            self.build()

        out = np.asarray(x, dtype=np.float32)
        self._cached_preactivations = []

        for dense, activation in zip(self.layers, self.activations):
            z = dense.forward(out)
            self._cached_preactivations.append(z)
            out = activation.forward(z)
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if not self._is_built:
            raise RuntimeError("Model is not built. Call build() or forward() first.")
        if len(self._cached_preactivations) != len(self.layers):
            raise RuntimeError("forward() must be called before backward().")

        grad = np.asarray(grad_output, dtype=np.float32)
        if grad.ndim == 1:
            grad = grad.reshape(1, -1)

        for idx in range(len(self.layers) - 1, -1, -1):
            dense = self.layers[idx]
            activation = self.activations[idx]
            z = self._cached_preactivations[idx]

            if activation.name == "softmax":
                if self.loss_function is not None and self.loss_function.name == "softmax_cross_entropy":
                    # For softmax-cross-entropy, grad from loss is already dL/dz.
                    grad_z = grad
                else:
                    # Jacobian-vector product: J_softmax(z)^T @ grad
                    probs = activation.forward(z)
                    dot = np.sum(grad * probs, axis=1, keepdims=True)
                    grad_z = probs * (grad - dot)
            else:
                grad_z = grad * activation.derivative(z)

            grad = dense.backward(grad_z)
        return grad

    def parameters(self) -> list[Parameter]:
        params: list[Parameter] = []
        for layer in self.layers:
            if hasattr(layer, "parameters"):
                params.extend(layer.parameters())
        return params

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        raise NotImplementedError

    def apply_regularization(self) -> float:
        raise NotImplementedError

    def update_weights(self) -> None:
        raise NotImplementedError

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        training_config: TrainingConfig | None = None,
    ) -> TrainingHistory:
        raise NotImplementedError

    def predict(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def save(self, path: str | Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: str | Path) -> "FeedForwardNeuralNetwork":
        raise NotImplementedError

    def plot_weight_distribution(self, layers: list[int]) -> None:
        raise NotImplementedError

    def plot_gradient_distribution(self, layers: list[int]) -> None:
        raise NotImplementedError

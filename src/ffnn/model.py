"""Main FFNN class placeholder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ModelConfig, TrainingConfig
from .core.autodiff import Tensor
from .core.module import Module
from .core.parameter import Parameter
from .init import BaseInitializer, ZeroInitializer, get_initializer
from .losses import BaseLoss, get_loss
from .nn import BaseActivation, DenseLayer, RMSNorm, get_activation
from .optim.adam import AdamOptimizer
from .optim.gradient_descent import GradientDescentOptimizer
from .training.history import TrainingHistory
from .visualization import (
    plot_loss_history as _plot_loss_history,
    plot_gradient_distribution as _plot_gradient_distribution,
    plot_weight_distribution as _plot_weight_distribution,
    render_distribution_frame,
    save_frames_as_gif,
)


class FeedForwardNeuralNetwork(Module):
    """kelas utama untuk FFNN. basically containing layer, loss, optimizer, and all the other bullshit"""

    def __init__(self, config: ModelConfig) -> None:
        """Inisialisasi container model dari konfigurasi global."""
        super().__init__()
        self.config = config
        self.layers: list[DenseLayer] = []
        self.normalizations: list[RMSNorm | None] = []
        self.activations: list[BaseActivation] = []
        self.loss_function: BaseLoss | None = None
        self.optimizer: GradientDescentOptimizer | AdamOptimizer | None = None
        self._cached_preactivations: list[np.ndarray] = []
        self._last_history: TrainingHistory | None = None
        self._is_built = False

    def _make_weight_initializer(self) -> BaseInitializer:
        """ngebuild initializer weight. implementasi diurus sama init/strategies.py"""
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
            return get_initializer(method, scale=init_cfg.gain, seed=init_cfg.seed)
        if method == "he":
            return get_initializer(method, seed=init_cfg.seed)
        if method == "zero":
            return get_initializer(method)

        return get_initializer(method)

    def _make_bias_initializer(self) -> BaseInitializer:
        """ngebuild initializer bias"""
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
        return ZeroInitializer()

    def build(self) -> None:
        """nge-build Dense layer, activation, loss, dan optimizer."""
        layer_sizes = self.config.layer_sizes
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes must contain at least input and output dimensions")

        expected_activations = len(layer_sizes) - 1
        if len(self.config.activations) != expected_activations:
            raise ValueError(
                f"activations length must be {expected_activations}, "
                f"got {len(self.config.activations)}"
            )

        if self.config.loss == "softmax_cross_entropy" and self.config.activations[-1] == "softmax":
            raise ValueError(
                "Configuration mismatch: loss='softmax_cross_entropy' expects logits, "
                "so final activation should NOT be 'softmax'. "
                "Use final activation 'linear', or switch loss to 'categorical_cross_entropy'."
            )

        self.layers = []
        self.normalizations = []
        self.activations = []
        self._cached_preactivations = []

        weight_initializer = self._make_weight_initializer()
        bias_initializer = self._make_bias_initializer()

        last_layer_idx = len(layer_sizes) - 2

        for layer_idx, (in_features, out_features, activation_name) in enumerate(
            zip(layer_sizes[:-1], layer_sizes[1:], self.config.activations)
        ):
            dense = DenseLayer(in_features=in_features, out_features=out_features, use_bias=True)
            dense.initialize(
                initializer=weight_initializer,
                bias_initializer=bias_initializer,
            )
            self.layers.append(dense)

            # RMSNorm dipasang hanya pada hidden layer, bukan output layer.
            if self.config.use_rmsnorm and layer_idx < last_layer_idx:
                norm = RMSNorm(normalized_shape=out_features, eps=self.config.rmsnorm_eps)
                norm.initialize()
                self.normalizations.append(norm)
            else:
                self.normalizations.append(None)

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
        """
        Menjalankan forward pass dari input sampai output model.
        """
        if not self._is_built:
            self.build()

        out = np.asarray(x, dtype=np.float32)
        self._cached_preactivations = []

        for dense, norm, activation in zip(self.layers, self.normalizations, self.activations):
            z = dense.forward(out)
            if norm is not None:
                z = norm.forward(z)

            self._cached_preactivations.append(z)
            out = activation.forward(z)
        return out

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        """
        Menjalankan backward pass dari grad output ke grad input.
        usagenya bakal expect input dari loss.backward()
        """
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
                    # For softmax-cross-entropy, treatment khusus soalnya grad output sudah berupa dL/dz
                    grad_z = grad
                else:
                    probs = activation.forward(z)
                    dot = np.sum(grad * probs, axis=1, keepdims=True)
                    grad_z = probs * (grad - dot)
            else:
                grad_z = grad * activation.derivative(z)

            norm = self.normalizations[idx]
            if norm is not None:
                grad_z = norm.backward(grad_z)

            grad = dense.backward(grad_z)
        self._apply_regularization_to_grads()
        return grad

    def parameters(self) -> list[Parameter]:
        """Mengumpulkan seluruh parameter trainable dari semua layer ke satu array"""
        params: list[Parameter] = []
        for layer, norm in zip(self.layers, self.normalizations):
            params.extend(layer.parameters())
            if norm is not None:
                params.extend(norm.parameters())
        return params

    def compute_loss(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Menghitung nilai loss dari prediksi model terhadap target.
        implementasi detail di loss.forward, di ffnn/losses.py
        """
        if self.loss_function is None:
            raise RuntimeError("Loss function is not initialized. Call build() first.")

        base_loss = float(self.loss_function.forward(y_true, y_pred))
        reg_loss = self.apply_regularization()
        return base_loss + reg_loss

    def apply_regularization(self) -> float:
        """Menghitung penalti regularisasi (L1/L2) untuk ditambahkan ke loss."""
        reg_cfg = self.config.regularization
        if reg_cfg.kind == "none" or reg_cfg.lambda_ <= 0.0:
            return 0.0

        lambda_ = float(reg_cfg.lambda_)
        penalty = 0.0
        for layer in self.layers:
            if layer.weight is None:
                continue
            w = layer.weight.data
            if reg_cfg.kind == "l1":
                penalty += float(np.sum(np.abs(w)))
            elif reg_cfg.kind == "l2":
                penalty += float(np.sum(w * w))
            else:
                raise ValueError(f"Unknown regularization kind: {reg_cfg.kind}")

        return lambda_ * penalty

    def update_weights(self) -> None:
        """Memperbarui bobot model dengan optimizer yang sedang dipakai."""
        if self.optimizer is None:
            raise RuntimeError("Optimizer is not initialized. Call build() first.")
        self.optimizer.step()

    def _apply_regularization_to_grads(self) -> None:
        """Menambahkan grad regularisasi ke grad weight setelah backward utama."""
        reg_cfg = self.config.regularization
        if reg_cfg.kind == "none" or reg_cfg.lambda_ <= 0.0:
            return

        lambda_ = float(reg_cfg.lambda_)
        for layer in self.layers:
            if layer.weight is None or not layer.weight.requires_grad:
                continue
            if layer.weight.grad is None:
                layer.weight.zero_grad()

            if reg_cfg.kind == "l1":
                layer.weight.grad += lambda_ * np.sign(layer.weight.data)
            elif reg_cfg.kind == "l2":
                layer.weight.grad += 2.0 * lambda_ * layer.weight.data
            else:
                raise ValueError(f"Unknown regularization kind: {reg_cfg.kind}")

    def _tensor_apply_activation(self, activation: BaseActivation, z: Tensor) -> Tensor:
        """Aplikasikan activation layer dalam mode autodiff."""
        name = activation.name
        if name == "linear":
            return z
        if name == "relu":
            return z.relu()
        if name == "sigmoid":
            return z.sigmoid()
        if name == "tanh":
            return z.tanh()
        if name == "softmax":
            return z.softmax(axis=1)
        if name == "leaky_relu":
            slope = float(getattr(activation, "negative_slope", 0.01))
            return z.leaky_relu(negative_slope=slope)
        if name == "elu":
            alpha = float(getattr(activation, "alpha", 1.0))
            return z.elu(alpha=alpha)
        raise ValueError(f"Unsupported activation for autodiff path: {name}")

    def _forward_autodiff(self, x: np.ndarray) -> tuple[Tensor, list[tuple[Parameter, Tensor]]]:
        """
        Forward pass versi autodiff.
        Return:
        - output Tensor
        - pasangan (Parameter asli, Tensor graph) untuk sinkronisasi grad.
        """
        out = Tensor(np.asarray(x, dtype=np.float32), requires_grad=False)
        param_bindings: list[tuple[Parameter, Tensor]] = []

        for dense, norm, activation in zip(self.layers, self.normalizations, self.activations):
            if dense.weight is None:
                raise RuntimeError("Dense layer weight is not initialized")

            w_t = Tensor(dense.weight.data, requires_grad=dense.weight.requires_grad)
            param_bindings.append((dense.weight, w_t))
            z = out @ w_t

            if dense.use_bias:
                if dense.bias is None:
                    raise RuntimeError("use_bias=True but dense.bias is missing")
                b_t = Tensor(dense.bias.data, requires_grad=dense.bias.requires_grad)
                param_bindings.append((dense.bias, b_t))
                z = z + b_t

            if norm is not None:
                eps = float(norm.eps) if norm.eps is not None else float(np.finfo(z.data.dtype).eps)
                inv_rms = ((z * z).mean(axis=-1, keepdims=True) + eps).log() * (-0.5)
                z = z * inv_rms.exp()
                
                if norm.scale is not None:
                    s_t = Tensor(norm.scale.data, requires_grad=norm.scale.requires_grad)
                    param_bindings.append((norm.scale, s_t))
                    z = z * s_t

            out = self._tensor_apply_activation(activation, z)

        return out, param_bindings

    def _autodiff_loss_tensor(self, y_true: np.ndarray, y_pred: Tensor) -> Tensor:
        """Bangun tensor loss untuk mode autodiff sesuai loss config model."""
        if self.loss_function is None:
            raise RuntimeError("Loss function is not initialized. Call build() first.")

        y_true_arr = np.asarray(y_true, dtype=y_pred.data.dtype)
        y_true_t = Tensor(y_true_arr, requires_grad=False)
        loss_name = self.loss_function.name
        eps = np.array(1e-12, dtype=y_pred.data.dtype)

        if loss_name == "mse":
            diff = y_pred - y_true_t
            return (diff * diff).mean()

        if loss_name == "binary_cross_entropy":
            pos = y_true_t * (y_pred + eps).log()
            neg = (1.0 - y_true_t) * (1.0 - y_pred + eps).log()
            return -(pos + neg).mean()

        if loss_name == "categorical_cross_entropy":
            return -(y_true_t * (y_pred + eps).log()).sum(axis=1).mean()

        if loss_name == "softmax_cross_entropy":
            probs = y_pred.softmax(axis=1)
            return -(y_true_t * (probs + eps).log()).sum(axis=1).mean()

        raise ValueError(f"Unsupported loss for autodiff path: {loss_name}")

    def _sync_autodiff_grads(self, bindings: list[tuple[Parameter, Tensor]]) -> None:
        """Salin grad dari Tensor graph ke Parameter.grad agar optimizer bisa update."""
        for param, tensor in bindings:
            if not param.requires_grad:
                param.grad = None
                continue
            if tensor.grad is None:
                param.zero_grad()
                continue
            param.set_grad(tensor.grad)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        training_config: TrainingConfig | None = None,
        distribution_layers: list[int] | None = None,
        save_distribution_gif: bool = False,
        distribution_kind: str = "weight",
        distribution_gif_path: str | Path | None = None,
        distribution_capture_every: int = 1,
        distribution_bins: int = 40,
        distribution_fps: int = 2,
    ) -> TrainingHistory:
        """Melatih model per-epoch dan mengembalikan riwayat train/validation loss."""
        if not self._is_built:
            self.build()
        if self.loss_function is None or self.optimizer is None:
            raise RuntimeError("Model build is incomplete (loss/optimizer missing).")

        cfg = training_config or TrainingConfig()
        if cfg.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if cfg.epochs <= 0:
            raise ValueError("epochs must be > 0")

        x_train_arr = np.asarray(x_train, dtype=np.float32)
        y_train_arr = np.asarray(y_train, dtype=np.float32)
        if x_train_arr.ndim != 2:
            raise ValueError(f"x_train must be 2D, got shape {x_train_arr.shape}")
        if y_train_arr.ndim == 1:
            y_train_arr = y_train_arr.reshape(-1, 1)
        if y_train_arr.ndim != 2:
            raise ValueError(f"y_train must be 1D/2D, got shape {y_train_arr.shape}")
        if x_train_arr.shape[0] != y_train_arr.shape[0]:
            raise ValueError("x_train and y_train must have same number of samples")

        if x_val is not None or y_val is not None:
            if x_val is None or y_val is None:
                raise ValueError("x_val and y_val must both be provided or both be None")
            x_val_arr = np.asarray(x_val, dtype=np.float32)
            y_val_arr = np.asarray(y_val, dtype=np.float32)
            if y_val_arr.ndim == 1:
                y_val_arr = y_val_arr.reshape(-1, 1)
        else:
            split = float(cfg.validation_split)
            if not 0.0 <= split < 1.0:
                raise ValueError("validation_split must be in [0.0, 1.0)")
            if split > 0.0 and x_train_arr.shape[0] >= 2:
                n_samples = x_train_arr.shape[0]
                n_val = max(1, int(round(n_samples * split)))
                n_val = min(n_val, n_samples - 1)
                split_idx = n_samples - n_val
                x_val_arr = x_train_arr[split_idx:]
                y_val_arr = y_train_arr[split_idx:]
                x_train_arr = x_train_arr[:split_idx]
                y_train_arr = y_train_arr[:split_idx]
            else:
                x_val_arr = None
                y_val_arr = None

        history = TrainingHistory()
        n_train = x_train_arr.shape[0]
        batch_size = int(cfg.batch_size)
        epochs = int(cfg.epochs)
        dist_frames: list[np.ndarray] = []
        if save_distribution_gif:
            if distribution_layers is None or len(distribution_layers) == 0:
                raise ValueError(
                    "distribution_layers must be provided when save_distribution_gif=True"
                )
            if distribution_kind not in {"weight", "gradient"}:
                raise ValueError("distribution_kind must be either 'weight' or 'gradient'")
            if distribution_capture_every <= 0:
                raise ValueError("distribution_capture_every must be > 0")

        for epoch in range(epochs):
            if cfg.shuffle:
                perm = np.random.permutation(n_train)
                x_epoch = x_train_arr[perm]
                y_epoch = y_train_arr[perm]
            else:
                x_epoch = x_train_arr
                y_epoch = y_train_arr

            running_loss = 0.0
            seen = 0
            capture_this_epoch = save_distribution_gif and ((epoch + 1) % distribution_capture_every == 0)

            for start in range(0, n_train, batch_size):
                end = min(start + batch_size, n_train)
                xb = x_epoch[start:end]
                yb = y_epoch[start:end]

                if self.config.use_autodiff:
                    y_pred_t, bindings = self._forward_autodiff(xb)
                    loss_t = self._autodiff_loss_tensor(yb, y_pred_t)
                    batch_loss = float(loss_t.data) + self.apply_regularization()
                    loss_t.backward()
                    self._sync_autodiff_grads(bindings)
                    self._apply_regularization_to_grads()
                else:
                    y_pred = self.forward(xb)
                    batch_loss = self.compute_loss(yb, y_pred)
                    grad_output = self.loss_function.backward(yb, y_pred)
                    self.backward(grad_output)

                if capture_this_epoch and end == n_train and distribution_kind == "gradient":
                    frame = render_distribution_frame(
                        self,
                        distribution_layers,
                        kind="gradient",
                        bins=distribution_bins,
                        title=f"Gradient Distribution - Epoch {epoch + 1}",
                    )
                    dist_frames.append(frame)

                self.update_weights()

                if capture_this_epoch and end == n_train and distribution_kind == "weight":
                    frame = render_distribution_frame(
                        self,
                        distribution_layers,
                        kind="weight",
                        bins=distribution_bins,
                        title=f"Weight Distribution - Epoch {epoch + 1}",
                    )
                    dist_frames.append(frame)

                self.optimizer.zero_grad()

                batch_n = end - start
                running_loss += batch_loss * batch_n
                seen += batch_n

            epoch_train_loss = running_loss / max(seen, 1)
            history.train_loss.append(float(epoch_train_loss))

            if x_val_arr is not None and y_val_arr is not None:
                y_val_pred = self.forward(x_val_arr)
                epoch_val_loss = self.compute_loss(y_val_arr, y_val_pred)
            else:
                epoch_val_loss = float("nan")
            history.val_loss.append(float(epoch_val_loss))

            if cfg.verbose == 1:
                done = epoch + 1
                total = epochs
                width = 20
                filled = int(width * done / total)
                bar = "#" * filled + "-" * (width - filled)
                print(
                    f"Epoch {done}/{total} [{bar}] "
                    f"train_loss={epoch_train_loss:.6f} val_loss={epoch_val_loss:.6f}"
                )

        if save_distribution_gif:
            output_path = (
                Path(distribution_gif_path)
                if distribution_gif_path is not None
                else Path(f"{distribution_kind}_distribution.gif")
            )
            save_frames_as_gif(dist_frames, output_path, fps=distribution_fps)
        self._last_history = history
        return history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Menghasilkan prediksi dari input tanpa mengubah parameter model."""
        return self.forward(x)

    def save(self, path: str | Path) -> None:
        """Menyimpan state model ke path tertentu."""
        from .io import save_model

        save_model(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "FeedForwardNeuralNetwork":
        """Memuat model dari file dan mengembalikan instance siap pakai."""
        from .io import load_model

        model = load_model(path)
        if not isinstance(model, cls):
            raise TypeError(f"Loaded object is not instance of {cls.__name__}")
        return model

    def plot_weight_distribution(
        self,
        layers: list[int],
        *,
        bins: int = 40,
        show: bool = True,
        title: str | None = None,
    ):
        """Plot distribusi bobot untuk layer-layer yang dipilih."""
        return _plot_weight_distribution(
            self,
            layers,
            bins=bins,
            show=show,
            title=title,
        )

    def plot_gradient_distribution(
        self,
        layers: list[int],
        *,
        bins: int = 40,
        show: bool = True,
        title: str | None = None,
    ):
        """Plot distribusi gradien bobot untuk layer-layer yang dipilih."""
        return _plot_gradient_distribution(
            self,
            layers,
            bins=bins,
            show=show,
            title=title,
        )

    def plot_loss_history(
        self,
        history: TrainingHistory | None = None,
        *,
        show: bool = True,
        title: str = "Loss Graph",
    ):
        """
        Plot kurva train_loss dan val_loss terhadap epoch.
        Jika history None, gunakan history terakhir dari fit().
        """
        hist = history if history is not None else self._last_history
        if hist is None:
            raise ValueError("No training history available. Run fit() first.")
        return _plot_loss_history(
            hist,
            show=show,
            title=title,
        )

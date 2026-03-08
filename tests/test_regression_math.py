import numpy as np
import pytest

from src.ffnn.config import ModelConfig
from src.ffnn.model import FeedForwardNeuralNetwork


def _finite_diff_grad(model, x, y, param, eps=1e-3):
    num_grad = np.zeros_like(param.data, dtype=np.float64)
    it = np.nditer(param.data, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(param.data[idx])

        param.data[idx] = orig + eps
        loss_pos = model.compute_loss(y, model.forward(x))

        param.data[idx] = orig - eps
        loss_neg = model.compute_loss(y, model.forward(x))

        param.data[idx] = orig
        num_grad[idx] = (loss_pos - loss_neg) / (2.0 * eps)
        it.iternext()
    return num_grad


def _make_binary_classification_data(n_samples=50, n_features=2, random_state=0):
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification

    x, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_features,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        class_sep=1.5,
        flip_y=0.0,
        random_state=random_state,
    )
    return x.astype(np.float32), y.astype(np.float32).reshape(-1, 1)


def test_small_network_gradient_check():
    cfg = ModelConfig(
        layer_sizes=[2, 3, 1],
        activations=["tanh", "linear"],
        loss="mse",
    )
    model = FeedForwardNeuralNetwork(cfg)
    model.build()

    x, y = _make_binary_classification_data(n_samples=50, n_features=2, random_state=0)

    y_pred = model.forward(x)
    grad_out = model.loss_function.backward(y, y_pred)
    model.backward(grad_out)

    analytic_w0 = model.layers[0].weight.grad.astype(np.float64)
    numeric_w0 = _finite_diff_grad(model, x, y, model.layers[0].weight)

    analytic_b1 = model.layers[1].bias.grad.astype(np.float64)
    numeric_b1 = _finite_diff_grad(model, x, y, model.layers[1].bias)

    max_err_w0 = np.max(np.abs(analytic_w0 - numeric_w0))
    max_err_b1 = np.max(np.abs(analytic_b1 - numeric_b1))

    assert max_err_w0 < 2e-2, f"weight grad check failed: {max_err_w0}"
    assert max_err_b1 < 2e-2, f"bias grad check failed: {max_err_b1}"

import numpy as np
import pytest

from src.ffnn.config import InitializerConfig, ModelConfig, OptimizerConfig, TrainingConfig
from src.ffnn.core.autodiff import Tensor
from src.ffnn.model import FeedForwardNeuralNetwork


def _finite_diff(param: np.ndarray, fn, eps: float = 1e-5) -> np.ndarray:
    grad = np.zeros_like(param, dtype=np.float64)
    it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(param[idx])

        param[idx] = orig + eps
        f_pos = float(fn())

        param[idx] = orig - eps
        f_neg = float(fn())

        param[idx] = orig
        grad[idx] = (f_pos - f_neg) / (2.0 * eps)
        it.iternext()
    return grad


def test_tensor_scalar_backward():
    x = Tensor(np.array(2.0, dtype=np.float32), requires_grad=True)
    y = x * x * 3.0 + x
    y.backward()
    assert x.grad is not None
    assert np.allclose(x.grad, np.array(13.0, dtype=np.float32), atol=1e-6)


def test_tensor_matmul_broadcast_gradients_match_finite_diff():
    rng = np.random.default_rng(123)
    x_data = rng.normal(0.0, 1.0, size=(5, 3)).astype(np.float64)
    w_data = rng.normal(0.0, 1.0, size=(3, 2)).astype(np.float64)
    b_data = rng.normal(0.0, 1.0, size=(2,)).astype(np.float64)

    x = Tensor(x_data, requires_grad=False)
    w = Tensor(w_data.copy(), requires_grad=True)
    b = Tensor(b_data.copy(), requires_grad=True)

    out = ((x @ w) + b).tanh().mean()
    out.backward()

    assert w.grad is not None
    assert b.grad is not None

    def fn_w() -> float:
        z = x_data @ w_data + b_data
        return float(np.mean(np.tanh(z)))

    def fn_b() -> float:
        z = x_data @ w_data + b_data
        return float(np.mean(np.tanh(z)))

    num_w = _finite_diff(w_data, fn_w)
    num_b = _finite_diff(b_data, fn_b)

    max_err_w = np.max(np.abs(w.grad - num_w))
    max_err_b = np.max(np.abs(b.grad - num_b))
    assert max_err_w < 1e-4, f"w grad mismatch: {max_err_w}"
    assert max_err_b < 1e-4, f"b grad mismatch: {max_err_b}"


def test_backward_requires_grad_for_non_scalar_output():
    x = Tensor(np.array([1.0, 2.0], dtype=np.float32), requires_grad=True)
    y = x * 2.0
    with pytest.raises(ValueError):
        y.backward()

    y.backward(grad=np.array([1.0, 1.0], dtype=np.float32))
    assert x.grad is not None
    assert np.allclose(x.grad, np.array([2.0, 2.0], dtype=np.float32), atol=1e-6)


def test_fnn_fit_with_autodiff_updates_weights():
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification

    x, y = make_classification(
        n_samples=50,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        random_state=12,
    )
    x = x.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    cfg = ModelConfig(
        layer_sizes=[4, 6, 1],
        activations=["tanh", "sigmoid"],
        loss="binary_cross_entropy",
        initializer=InitializerConfig(method="uniform", seed=7),
        optimizer=OptimizerConfig(name="gradient_descent", learning_rate=0.02),
        use_autodiff=True,
    )
    model = FeedForwardNeuralNetwork(cfg)
    model.build()
    w_before = model.layers[0].weight.data.copy()

    history = model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=10, epochs=5, verbose=0, validation_split=0.2),
    )

    w_after = model.layers[0].weight.data
    assert not np.allclose(w_before, w_after)
    assert len(history.train_loss) == 5
    assert np.isfinite(history.train_loss).all()

import numpy as np
import pytest

from src.ffnn.config import ModelConfig, TrainingConfig
from src.ffnn.model import FeedForwardNeuralNetwork
from src.ffnn.nn.normalization import RMSNorm


def _rms_out(x: np.ndarray, scale: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * scale


def test_forward():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(5, 7)).astype(np.float32)

    norm = RMSNorm(normalized_shape=7, eps=1e-8)
    norm.initialize()
    norm.scale.data = rng.normal(size=(7,)).astype(np.float32)

    out = norm.forward(x)
    ref = _rms_out(x, norm.scale.data, norm.eps)

    assert out.shape == x.shape
    assert np.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_backward_grad():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(4, 6)).astype(np.float64)
    grad_out = rng.normal(size=(4, 6)).astype(np.float64)
    scale = rng.normal(size=(6,)).astype(np.float64)
    eps = 1e-8

    norm = RMSNorm(normalized_shape=6, eps=eps)
    norm.initialize()
    norm.scale.data = scale.astype(np.float64)

    _ = norm.forward(x)
    grad_in = norm.backward(grad_out)
    grad_scale = norm.scale.grad

    def loss_fn(x_val: np.ndarray, scale_val: np.ndarray) -> float:
        return float(np.sum(_rms_out(x_val, scale_val, eps) * grad_out))

    h = 1e-6

    num_grad_in = np.zeros_like(x)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            xp = x.copy()
            xm = x.copy()
            xp[i, j] += h
            xm[i, j] -= h
            num_grad_in[i, j] = (loss_fn(xp, scale) - loss_fn(xm, scale)) / (2.0 * h)

    num_grad_scale = np.zeros_like(scale)
    for j in range(scale.shape[0]):
        sp = scale.copy()
        sm = scale.copy()
        sp[j] += h
        sm[j] -= h
        num_grad_scale[j] = (loss_fn(x, sp) - loss_fn(x, sm)) / (2.0 * h)

    assert np.allclose(grad_in, num_grad_in, atol=1e-5, rtol=1e-4)
    assert grad_scale is not None
    assert np.allclose(grad_scale, num_grad_scale, atol=1e-5, rtol=1e-4)


def test_multi_dim():
    rng = np.random.default_rng(202)
    x = rng.normal(size=(2, 3, 4)).astype(np.float32)

    norm = RMSNorm(normalized_shape=(3, 4), eps=1e-8)
    norm.initialize()
    out = norm.forward(x)

    rms = np.sqrt(np.mean(x * x, axis=(-2, -1), keepdims=True) + 1e-8)
    ref = (x / rms) * norm.scale.data

    assert out.shape == x.shape
    assert np.allclose(out, ref, atol=1e-6, rtol=1e-5)


def test_fit_save_load(tmp_path):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(60, 5)).astype(np.float32)
    y_idx = (x[:, 0] + 0.5 * x[:, 1] > 0.0).astype(np.int32)
    y = np.zeros((x.shape[0], 2), dtype=np.float32)
    y[np.arange(x.shape[0]), y_idx] = 1.0

    cfg = ModelConfig(
        layer_sizes=[5, 10, 2],
        activations=["relu", "softmax"],
        loss="categorical_cross_entropy",
        use_rmsnorm=True,
        rmsnorm_eps=1e-8,
    )
    model = FeedForwardNeuralNetwork(cfg)

    history = model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=16, epochs=3, verbose=0, validation_split=0.2),
    )

    assert len(history.train_loss) == 3
    assert len(model.normalizations) == len(model.layers)
    assert model.normalizations[0] is not None
    assert model.normalizations[-1] is None

    pred_before = model.predict(x)
    save_path = tmp_path / "ffnn_rmsnorm"
    model.save(save_path)

    loaded = FeedForwardNeuralNetwork.load(save_path)
    pred_after = loaded.predict(x)

    assert np.allclose(pred_before, pred_after, atol=1e-7, rtol=1e-6)


def _torch_parity(
    shape: tuple[int, ...],
    normalized_shape: int | tuple[int, ...],
    elementwise_affine: bool,
    eps: float | None,
) -> None:
    torch = pytest.importorskip("torch")

    rng = np.random.default_rng(123)
    x_np = rng.normal(size=shape).astype(np.float32)

    my_norm = RMSNorm(
        normalized_shape=normalized_shape,
        eps=eps,
        elementwise_affine=elementwise_affine,
    )
    my_norm.initialize()

    torch_norm = torch.nn.RMSNorm(
        normalized_shape=normalized_shape,
        eps=eps,
        elementwise_affine=elementwise_affine,
        dtype=torch.float32,
    )

    if elementwise_affine:
        gamma_np = rng.normal(size=tuple(torch_norm.weight.shape)).astype(np.float32)
        my_norm.scale.data[...] = gamma_np
        with torch.no_grad():
            torch_norm.weight.copy_(torch.from_numpy(gamma_np))

    my_out = my_norm.forward(x_np)
    torch_out = torch_norm(torch.from_numpy(x_np)).detach().cpu().numpy()

    assert my_out.shape == torch_out.shape
    assert np.allclose(my_out, torch_out, atol=1e-6, rtol=1e-5)


def test_torch_parity_basic():
    _torch_parity(shape=(8, 16), normalized_shape=16, elementwise_affine=True, eps=1e-8)


def test_torch_parity_multi():
    _torch_parity(
        shape=(3, 4, 5), normalized_shape=(4, 5), elementwise_affine=True, eps=1e-8
    )


def test_torch_parity_no_affine():
    _torch_parity(
        shape=(2, 3, 7), normalized_shape=7, elementwise_affine=False, eps=None
    )


def test_inv_input_scale():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(6, 9)).astype(np.float32)
    alpha = 3.5

    norm = RMSNorm(normalized_shape=9, eps=1e-8)
    norm.initialize()
    norm.scale.data = rng.normal(size=(9,)).astype(np.float32)

    y = norm.forward(x)
    y_scaled = norm.forward(alpha * x)

    assert np.allclose(y, y_scaled, atol=1e-5, rtol=1e-5)


def test_inv_weight_scale():
    rng = np.random.default_rng(24)
    x = rng.normal(size=(5, 4)).astype(np.float32)
    w = rng.normal(size=(4, 7)).astype(np.float32)
    alpha = 2.75

    norm = RMSNorm(normalized_shape=7, eps=1e-8)
    norm.initialize()
    norm.scale.data = rng.normal(size=(7,)).astype(np.float32)

    z = x @ w
    z_scaled = x @ (alpha * w)

    y = norm.forward(z)
    y_scaled = norm.forward(z_scaled)

    assert np.allclose(y, y_scaled, atol=1e-5, rtol=1e-5)


def test_not_inv_shift():
    rng = np.random.default_rng(777)
    x = rng.normal(size=(4, 8)).astype(np.float32)

    norm = RMSNorm(normalized_shape=8, eps=1e-8)
    norm.initialize()
    norm.scale.data = rng.normal(size=(8,)).astype(np.float32)

    y = norm.forward(x)
    y_shifted = norm.forward(x + 0.5)

    assert not np.allclose(y, y_shifted, atol=1e-6, rtol=1e-6)

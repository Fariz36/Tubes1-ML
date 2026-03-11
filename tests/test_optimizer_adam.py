import numpy as np
import pytest

from src.ffnn.config import ModelConfig, OptimizerConfig, TrainingConfig
from src.ffnn.core.parameter import Parameter
from src.ffnn.model import FeedForwardNeuralNetwork
from src.ffnn.optim.adam import AdamOptimizer


def test_adam_single_step_matches_reference_formula():
    param = Parameter(data=np.array([1.0, -2.0], dtype=np.float32))
    grad = np.array([0.1, -0.2], dtype=np.float32)
    param.set_grad(grad)

    lr = 1e-3
    b1 = 0.9
    b2 = 0.999
    eps = 1e-8
    opt = AdamOptimizer(
        parameters=[param],
        learning_rate=lr,
        beta1=b1,
        beta2=b2,
        epsilon=eps,
    )

    before = param.data.copy()
    opt.step()

    m = (1.0 - b1) * grad
    v = (1.0 - b2) * (grad * grad)
    m_hat = m / (1.0 - b1)
    v_hat = v / (1.0 - b2)
    expected = before - lr * (m_hat / (np.sqrt(v_hat) + eps))

    assert np.allclose(param.data, expected, atol=1e-7, rtol=1e-6)


def test_model_fit_runs_with_adam_optimizer():
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification

    x, y = make_classification(
        n_samples=50,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        random_state=21,
    )
    x = x.astype(np.float32)
    y = y.astype(np.float32).reshape(-1, 1)

    cfg = ModelConfig(
        layer_sizes=[4, 6, 1],
        activations=["tanh", "sigmoid"],
        loss="binary_cross_entropy",
        optimizer=OptimizerConfig(name="adam", learning_rate=0.01),
    )
    model = FeedForwardNeuralNetwork(cfg)
    history = model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=10, epochs=4, verbose=0, validation_split=0.2),
    )

    assert len(history.train_loss) == 4
    assert np.isfinite(history.train_loss).all()


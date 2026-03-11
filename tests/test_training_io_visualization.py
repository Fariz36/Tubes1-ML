import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mplconfig"))

from src.ffnn.config import ModelConfig, TrainingConfig
from src.ffnn.model import FeedForwardNeuralNetwork


def _make_classification_data(n_samples=50, n_features=4, n_classes=3, random_state=0):
    pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification

    n_informative = max(min(n_features, 4), 3)
    x, y_idx = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=0,
        n_repeated=0,
        n_classes=n_classes,
        n_clusters_per_class=1,
        class_sep=1.5,
        random_state=random_state,
    )
    y = np.zeros((n_samples, n_classes), dtype=np.float32)
    y[np.arange(n_samples), y_idx] = 1.0
    x = x.astype(np.float32)
    return x, y


def test_fit_smoke_and_save_load_consistency(tmp_path):
    x, y = _make_classification_data(n_samples=50, n_features=5, n_classes=3, random_state=1)

    cfg = ModelConfig(
        layer_sizes=[5, 8, 3],
        activations=["relu", "softmax"],
        loss="categorical_cross_entropy",
    )
    model = FeedForwardNeuralNetwork(cfg)

    history = model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=16, epochs=3, verbose=0, validation_split=0.2),
    )

    assert len(history.train_loss) == 3
    assert len(history.val_loss) == 3
    assert np.isfinite(history.train_loss).all()

    x_test, _ = _make_classification_data(n_samples=50, n_features=5, n_classes=3, random_state=11)
    pred_before = model.predict(x_test)

    model_path = tmp_path / "ffnn_cls_model"
    model.save(model_path)

    loaded = FeedForwardNeuralNetwork.load(model_path)
    pred_after = loaded.predict(x_test)

    assert pred_before.shape == pred_after.shape
    assert np.allclose(pred_before, pred_after, atol=1e-7, rtol=1e-6)


def test_visualization_save_and_gif(tmp_path):
    x, y = _make_classification_data(n_samples=50, n_features=4, n_classes=3, random_state=7)

    cfg = ModelConfig(
        layer_sizes=[4, 6, 3],
        activations=["relu", "softmax"],
        loss="categorical_cross_entropy",
    )
    model = FeedForwardNeuralNetwork(cfg)

    # Run one short fit so weights are initialized/updated.
    model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=12, epochs=1, verbose=0, validation_split=0.2),
    )

    # Create gradients once so gradient distribution can be plotted.
    y_pred = model.forward(x[:12])
    grad = model.loss_function.backward(y[:12], y_pred)
    model.backward(grad)

    fig_w, _ = model.plot_weight_distribution([0, 1], show=False)
    fig_g, _ = model.plot_gradient_distribution([0, 1], show=False)

    weight_plot_path = tmp_path / "weight_dist.png"
    grad_plot_path = tmp_path / "grad_dist.png"
    fig_w.savefig(weight_plot_path)
    fig_g.savefig(grad_plot_path)
    fig_w.clf()
    fig_g.clf()

    assert weight_plot_path.exists() and weight_plot_path.stat().st_size > 0
    assert grad_plot_path.exists() and grad_plot_path.stat().st_size > 0

    gif_path = Path(tmp_path) / "weight_dist.gif"
    model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=12, epochs=3, verbose=0, validation_split=0.2),
        distribution_layers=[0, 1],
        save_distribution_gif=True,
        distribution_kind="weight",
        distribution_gif_path=gif_path,
        distribution_capture_every=1,
        distribution_bins=20,
        distribution_fps=2,
    )

    assert gif_path.exists() and gif_path.stat().st_size > 0


def test_loss_history_plot_and_verbose_epoch_output(tmp_path, capsys):
    x, y = _make_classification_data(n_samples=5000, n_features=7, n_classes=3, random_state=21)

    cfg = ModelConfig(
        layer_sizes=[7, 6, 3],
        activations=["relu", "softmax"],
        loss="categorical_cross_entropy",
    )
    model = FeedForwardNeuralNetwork(cfg)

    history = model.fit(
        x,
        y,
        training_config=TrainingConfig(batch_size=100, epochs=50, verbose=1, validation_split=0.2),
    )

    y_pred = model.predict(x) 
    y_true_cls = np.argmax(y, axis=1)
    y_pred_cls = np.argmax(y_pred, axis=1)
    acc = np.mean(y_true_cls == y_pred_cls)
    
    with capsys.disabled():
        print(f"final_accuracy={acc:.4f}")


    out = capsys.readouterr().out
    for i in range(1, 51):
        assert f"Epoch {i}/50" in out

    fig, _ = model.plot_loss_history(history, show=False)
    fig.savefig("./loss_vs_epoch.png")
    fig.clf()

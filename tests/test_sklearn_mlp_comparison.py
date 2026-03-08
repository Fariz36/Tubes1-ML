import warnings

import numpy as np
import pytest

from src.ffnn.config import InitializerConfig, ModelConfig, OptimizerConfig, TrainingConfig
from src.ffnn.model import FeedForwardNeuralNetwork


def test_compare_with_sklearn_mlp_on_binary_classification():
    sklearn = pytest.importorskip("sklearn")
    from sklearn.datasets import make_classification
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    np.random.seed(42)
    n_samples = 1000
    x, y = make_classification(
        n_samples=n_samples,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_repeated=0,
        n_classes=2,
        class_sep=1.8,
        flip_y=0.01,
        random_state=42,
    )
    assert x.shape[0] >= 50

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)
    y_train_2d = y_train.astype(np.float32).reshape(-1, 1)

    cfg = ModelConfig(
        layer_sizes=[x_train.shape[1], 8, 1],
        activations=["tanh", "sigmoid"],
        loss="binary_cross_entropy",
        initializer=InitializerConfig(method="uniform", seed=42),
        optimizer=OptimizerConfig(name="gradient_descent", learning_rate=0.02),
    )
    model = FeedForwardNeuralNetwork(cfg)
    model.fit(
        x_train,
        y_train_2d,
        training_config=TrainingConfig(
            batch_size=16,
            epochs=300,
            verbose=0,
            validation_split=0.0,
            shuffle=True,
        ),
    )

    y_prob_ours = model.predict(x_test).reshape(-1)
    y_pred_ours = (y_prob_ours >= 0.5).astype(np.int32)
    acc_ours = float(np.mean(y_pred_ours == y_test))

    skl_mlp = MLPClassifier(
        hidden_layer_sizes=(8,),
        activation="tanh",
        solver="sgd",
        learning_rate_init=0.01,
        batch_size=16,
        max_iter=600,
        random_state=42,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        skl_mlp.fit(x_train, y_train)
    acc_sklearn = float(skl_mlp.score(x_test, y_test))

    assert acc_ours >= 0.75, f"our MLP accuracy too low: {acc_ours:.4f}"
    assert acc_sklearn >= 0.75, f"sklearn MLP accuracy too low: {acc_sklearn:.4f}"
    
    print(f"Accuracy comparison: ours={acc_ours:.4f}, sklearn={acc_sklearn:.4f}")
    print(f"number of different predictions: {np.sum(y_pred_ours != y_test)} out of {y_test.shape[0]}")

    assert abs(acc_ours - acc_sklearn) <= 0.05, (
        f"accuracy gap too large, ours={acc_ours:.4f}, sklearn={acc_sklearn:.4f}"
    )

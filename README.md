# FFNN (Tubes 1 IF3270)

## 1) Setup

```bash
cd /home/fariz/TUGAS_ITB/ML/Tubes1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Quick Start (Train + Predict)

Jalankan dari root project (`Tubes1`) supaya import `src.ffnn.*` bisa langsung dipakai.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.ffnn.config import ModelConfig, OptimizerConfig, TrainingConfig
from src.ffnn.model import FeedForwardNeuralNetwork

# Data biner
x, y = make_classification(
    n_samples=50,
    n_features=6,
    n_informative=4,
    n_redundant=0,
    random_state=42,
)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42, stratify=y
)
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train).astype(np.float32)
x_test = scaler.transform(x_test).astype(np.float32)
y_train = y_train.astype(np.float32).reshape(-1, 1)

config = ModelConfig(
    layer_sizes=[6, 8, 1],
    activations=["tanh", "sigmoid"],
    loss="binary_cross_entropy",
    optimizer=OptimizerConfig(name="gradient_descent", learning_rate=0.02),
)
model = FeedForwardNeuralNetwork(config)

history = model.fit(
    x_train,
    y_train,
    training_config=TrainingConfig(batch_size=10, epochs=100, verbose=1, validation_split=0.2),
)

y_prob = model.predict(x_test).reshape(-1)
y_pred = (y_prob >= 0.5).astype(np.int32)
print("train loss terakhir:", history.train_loss[-1])
print("pred shape:", y_pred.shape)
```

## 3) Save / Load Model

```python
from src.ffnn.model import FeedForwardNeuralNetwork

model.save("artifacts/ffnn_model")  # disimpan sebagai .npz
loaded = FeedForwardNeuralNetwork.load("artifacts/ffnn_model")

# cek konsistensi prediksi
pred1 = model.predict(x_test)
pred2 = loaded.predict(x_test)
print(np.allclose(pred1, pred2))
```

## 4) Plot Distribusi dan GIF

```python
# Plot statis
fig_w, _ = model.plot_weight_distribution([0, 1], bins=30, show=False)
fig_w.savefig("artifacts/weight_dist.png")

# Buat GIF distribusi weight per epoch saat training
model.fit(
    x_train,
    y_train,
    training_config=TrainingConfig(batch_size=10, epochs=5, verbose=0, validation_split=0.2),
    distribution_layers=[0, 1],
    save_distribution_gif=True,
    distribution_kind="weight",          # "weight" atau "gradient"
    distribution_gif_path="artifacts/weight_dist.gif",
    distribution_capture_every=1,
    distribution_bins=20,
    distribution_fps=2,
)
```

## 5) Menjalankan Test

```bash
cd /home/fariz/TUGAS_ITB/ML/Tubes1
pytest -q
```

## Catatan

- Optimizer yang aman dipakai saat ini: `gradient_descent`.
- Jika ingin membandingkan baseline, lihat test komparasi sklearn di `tests/test_sklearn_mlp_comparison.py`.

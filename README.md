# Feed Forward Neural Network (FFNN) from Scratch

> Tugas Besar 1 - IF3270 Pembelajaran Mesin 2026
<p align="center">
    <img src="./doc/ffnn_diagram.webp">
</p>
    <h3 align="center">FFNN</h3>
<p align="center">
    Creating a Feed Forward Neural Network from scratch using python
    <br />
    <br />
    <a href="https://github.com/Fariz36/Tubes1-ML/releases/">Releases</a>
    ·
    <a href="./doc/IF3270_Tugas-Besar-1_Kelompok17-info loker buat kp.pdf">Project Report & Specification (Bahasa Indonesia)</a>
</p>

## Table of Contents <a name="table-of-contents"></a>

- [Tim](#team)
- [Tentang Repo](#about)
- [Cara Menjalankan](#how-to-run)

---

## Tim <a name="team"></a>
<div align="right">(<a href="#table-of-contents">back to top</a>)</div> 

<table>
       <tr align="left">
         <td><b>NIM</b></td>
         <td><b>Name</b></td>
         <td align="center"><b>GitHub</b></td>
       </tr>
       <tr align="left">
         <td>13523069</td>  
         <td>Mochammad Fariz Rifqi Rizqullah</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/Fariz36" ><img src="https://avatars.githubusercontent.com/u/72541852?v=4" width="48px;" alt=""/> <br/> <sub><b> @Fariz36 </b></sub></a><br/>
           </div>
         </td>
       </tr>
       <tr align="left">
         <td>13523085</td>
         <td>Muhammad Jibril Ibrahim</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/BoredAngel" ><img src="https://avatars.githubusercontent.com/u/168176400?v=4" width="48px;" alt=""/> <br/> <sub><b> @BoredAngel </b></sub></a><br/>
           </div>
         </td>
       </tr>
         <tr align="left">
         <td>13523090</td>
         <td>Nayaka Ghana Subrata</td>
         <td align="center" >
           <div style="margin-right: 20px;">
           <a href="https://github.com/Nayekah" ><img src="https://avatars.githubusercontent.com/u/138268904?v=4" width="48px;" alt=""/> <br/> <sub><b> @Nayekah </b></sub></a><br/>
           </div>
         </td>
       </tr>
</table>

---

## Tentang Repo <a name="about"></a>
<div align="right">(<a href="#table-of-contents">back to top</a>)</div>  

<p align="justify">Proyek ini adalah tugas besar pertama dari mata kuliah IF3270 Pembeljaran Mesin 2026 pada  <a href="https://itb.ac.id" target="_blank">Institut Teknologi Bandung</a>.</p>

<p align="justify">Proyek ini berfokus pada implementasi Feed Forward Neural Network (FFNN) dari nol (from scratch) tanpa menggunakan pustaka deep learning tingkat tinggi seperti scikit-learn. Implementasi ini mencakup berbagai komponen penting dalam jaringan saraf, seperti inisialisasi bobot, fungsi aktivasi, fungsi loss, serta proses forward propagation dan backpropagation untuk menghitung gradien dan memperbarui bobot menggunakan metode gradient descent. Selain itu, dilakukan pula analisis terhadap pengaruh berbagai hyperparameter, seperti jumlah layer dan neuron, fungsi aktivasi, learning rate, serta penggunaan teknik regularisasi terhadap performa model. Hasil model yang diimplementasikan kemudian dibandingkan dengan model jaringan saraf yang tersedia pada pustaka scikit-learn untuk mengevaluasi hasil dari implementasi serta memahami perbedaan performa dan karakteristik antar pendekatan yang telah dibuat. </p>

--- 

## Cara Menjalankan <a name="how-to-run"></a>

### Requirements
- Python 3.8
- Dependencies (listed [here](./requirements.txt))


### 1) Setup (using python venv)

```bash
git clone https://github.com/Fariz36/Tubes1-ML.git
cd TUBES1-ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2) Quick Start (Train + Predict)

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
ctivations=["tanh", "sigmoid"],
    loss="binary_cross_entropy",
    optimi
config = ModelConfig(
    layer_sizes=[6, 8, 1],
    azer=OptimizerConfig(name="gradient_descent", learning_rate=0.02),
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

### 3) Save / Load Model

```python
from src.ffnn.model import FeedForwardNeuralNetwork

model.save("artifacts/ffnn_model")  # disimpan sebagai .npz
loaded = FeedForwardNeuralNetwork.load("artifacts/ffnn_model")

# cek konsistensi prediksi
pred1 = model.predict(x_test)
pred2 = loaded.predict(x_test)
print(np.allclose(pred1, pred2))
```


### 4) Plot Distribusi dan GIF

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

### 5) Menjalankan Test

```bash
pytest -q
```

---

## Pembagian Tugas <a name="task-division"></a>

| NIM | Pembagian Tugas |
|:-----|:------:|
| 13523069    |Berkontribusi pada pembuatan FFNN, laporan, dan notebook       |
| 13523085    |Berkontribusi pada pembuatan FFNN, laporan, dan notebook       |
| 13523090    |Berkontribusi pada pembuatan FFNN, laporan, dan notebook       |


---
<div align="right">(<a href="#table-of-contents">back to top</a>)</div>  

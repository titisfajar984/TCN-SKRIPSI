# TCN-SKRIPSI — Prediksi Harga Pangan Pasar Modern Jawa Timur (Papan Pasar)

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-Bayesian%20Optimization-2A7FFF)
![Flask](https://img.shields.io/badge/Flask-3.0.3-000000?logo=flask&logoColor=white)
![Chart.js](https://img.shields.io/badge/Chart.js-Visualization-FF6384?logo=chartdotjs&logoColor=white)
![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-CDN-06B6D4?logo=tailwindcss&logoColor=white)

Repositori kode, model terlatih, hasil evaluasi, dan aplikasi web (**Papan Pasar**) untuk skripsi:

> **Temporal Convolutional Network Based on Time Series Data Analysis for Food Price Prediction in the East Java Modern Market**

---

## Informasi Akademik

| Keterangan | Detail |
| :--- | :--- |
| **Penulis** | Titis Fajar Nurdiansyah (NPM `22081010086`) |
| **Dosen Pembimbing I** | Eva Yulia Puspaningrum, S.Kom., M.Kom. |
| **Dosen Pembimbing II** | Chrystia Aji Putra, S.Kom., M.T. |
| **Program Studi** | S1 Informatika — Fakultas Ilmu Komputer |
| **Institusi** | Universitas Pembangunan Nasional "Veteran" Jawa Timur, Surabaya |
| **Tahun** | 2026 |

---

## Ringkasan Penelitian

Fluktuasi harga komoditas pangan strategis di Jawa Timur menimbulkan ketidakpastian bagi produsen, distributor, pemerintah, maupun masyarakat. Proyek ini mengimplementasikan **Temporal Convolutional Network (TCN)** yang dioptimasi menggunakan **Bayesian Optimization (Optuna — TPE Sampler)** untuk memprediksi harga harian **10 komoditas pangan strategis** di pasar modern Jawa Timur pada tiga horizon prediksi: **H+7**, **H+15**, dan **H+30**.

### 10 Komoditas Strategis
`Bawang Merah` · `Bawang Putih` · `Beras` · `Cabai Merah` · `Cabai Rawit` · `Daging Ayam` · `Daging Sapi` · `Gula Pasir` · `Minyak Goreng` · `Telur Ayam`

### Pipeline & Metodologi
1. **Sumber Data:** PIHPS Bank Indonesia (Pasar Modern Jawa Timur), data harian (`2017-07-03` s.d. `2025-10-29`).
2. **Preprocessing:** Imputasi *missing value* dengan *forward fill* & *backward fill* per komoditas. *Outlier* (IQR) **dipertahankan** karena merepresentasikan volatilitas pasar nyata.
3. **Feature Engineering (15 Fitur *Backward-Looking*):**
   - Harga: `Price`
   - Lag: `Lag_1`, `Lag_3`, `Lag_7`, `Lag_14`, `Lag_30`
   - Moving Average: `MA_7`, `MA_14`, `MA_30`
   - Exponential Moving Average: `EMA_7`, `EMA_14`, `EMA_30`
   - Volatilitas: `STD_7`
   - Siklikal kalender: `Sin_Day`, `Cos_Day`
   - Total data bersih siap latih: **21.430 baris** (dari 21.730 baris sebelum menghapus 30 baris awal `NaN` per komoditas).
4. **Normalisasi & Pembagian Data:**
   - `MinMaxScaler` (0–1) di-*fit* **hanya pada data training** untuk mencegah *data leakage*.
   - *Sliding window* dengan **lookback = 60 hari**.
   - *Chronological split* (tanpa *shuffle*): **70% Train / 15% Validation / 15% Test**.
5. **Arsitektur Model (`TCNModel`):**
   - *Causal Dilated 1D Convolution* (`CausalConv1d`)
   - *Residual Block* (`TCNBlock`): 2× `CausalConv1d` → `BatchNorm1d` → `ReLU` → `Dropout` + *Residual Connection*
   - *Fully Connected Layer* (`nn.Linear`) untuk *direct multi-step forecasting*
   - **Baseline:** `num_filters=64`, `kernel_size=3`, `num_layers=3`, `dropout=0.2`, `lr=0.001`, `batch_size=32`, `epochs=100`, `patience=10` (**66.951 parameter**).
6. **Hyperparameter Tuning (Optuna):**
   - `TPESampler` + `MedianPruner`, **30 trial** per kombinasi horizon × komoditas (30 studi).
   - *Search space:* `num_filters ∈ {32, 64, 128}`, `kernel_size ∈ {3, 5, 7}`, `num_layers ∈ [2, 4]`, `dropout ∈ [0.10, 0.40]`, `dilation_base ∈ {2, 4}`, `learning_rate ∈ [1e-4, 1e-2]`, `batch_size ∈ {16, 32}`, `weight_decay ∈ [1e-6, 1e-3]`.
   - Total artefak model: **60 model `.pth`** (30 Baseline + 30 Optimized).

---

## Hasil Evaluasi Utama

Rata-rata performa pada *test set* di seluruh 10 komoditas (sumber: `outputs/metrics/comparison_table.csv` / *Figure 4.25*):

| Horizon | Model | RMSE (Rp) | MAE (Rp) | MAPE (%) | Penurunan Error (RMSE / MAE / MAPE) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **H+7** | Baseline | 1.749,71 | 1.306,08 | 2,81% | — |
| **H+7** | **Optimized** | **1.427,05** | **1.011,99** | **1,76%** | **18,44% / 22,52% / 37,37%** |
| **H+15** | Baseline | 2.527,21 | 1.923,29 | 3,80% | — |
| **H+15** | **Optimized** | **2.190,12** | **1.608,70** | **3,02%** | **13,34% / 16,36% / 20,53%** |
| **H+30** | Baseline | 3.484,02 | 2.628,31 | 5,35% | — |
| **H+30** | **Optimized** | **2.910,98** | **2.137,05** | **4,22%** | **16,45% / 18,69% / 21,12%** |

> Hasil evaluasi lengkap per komoditas (60 baris) tersedia di [`outputs/metrics/evaluation_results.csv`](outputs/metrics/evaluation_results.csv) dan hyperparameter terbaik di [`outputs/metrics/best_hyperparams.json`](outputs/metrics/best_hyperparams.json).

### Visualisasi Heatmap MAPE (Baseline vs Optimized)

| Horizon H+7 | Horizon H+15 | Horizon H+30 |
| :---: | :---: | :---: |
| ![Heatmap H+7](outputs/plots/heatmap_mape_h7.png) | ![Heatmap H+15](outputs/plots/heatmap_mape_h15.png) | ![Heatmap H+30](outputs/plots/heatmap_mape_h30.png) |

---

## Struktur Repositori

```text
TCN-SKRIPSI/
├── skripsi_tcn_notebook_refactored3.ipynb   # Notebook FINAL (sesuai tabel & hasil utama skripsi)
├── skripsi_tcn_notebook_refactored2.ipynb   # Notebook versi sebelumnya (referensi heatmap & grafik awal)
├── data/
│   ├── raw/                                 # Dataset mentah PIHPS
│   └── processed/                           # cleaned_data.csv, featured_data.csv, scalers_h*.pkl, config.pkl
├── model/                                   # 60 bobot model FINAL (30 baseline + 30 optimized .pth)
├── outputs/
│   ├── metrics/                             # comparison_table.csv, evaluation_results.csv, best_hyperparams.json
│   ├── optuna/                              # Plot hasil optimasi Optuna
│   └── plots/                               # Heatmap MAPE, kurva training, grafik prediksi vs aktual
├── deployment/                              # Aplikasi web "Papan Pasar" (Flask + Chart.js + Tailwind CSS)
│   ├── app.py                               # Server REST API Flask
│   ├── inference.py                         # Pipeline preprocessing & inferensi model TCN
│   ├── tcn_model.py                         # Definisi kelas CausalConv1d, TCNBlock, TCNModel
│   ├── requirements.txt                     # Dependensi Python untuk deployment
│   ├── config/                              # model_config.json & best_hyperparams.json (inference-only)
│   ├── data/                                # harga_10komoditas_2017-2025-1.csv
│   ├── models/                              # Bobot model (.pth) untuk serving
│   ├── scalers/                             # scalers_h7.pkl, scalers_h15.pkl, scalers_h30.pkl
│   ├── static/                              # chart.min.js (lokal)
│   └── templates/                           # index.html (UI Papan Pasar)
├── results/                                 # Artefak EDA & statistik deskriptif
├── results_all_commodities/                 # Hasil eksperimen per komoditas
├── notebook/                                # Notebook eksperimen & eksplorasi
└── Another/                                 # Arsip backup notebook, paket deployment, & dokumentasi
```

---

## Cara Menjalankan

### 1. Clone Repositori
```bash
git clone https://github.com/titisfajar984/TCN-SKRIPSI.git
cd TCN-SKRIPSI
```

### 2. Menjalankan Aplikasi Web **Papan Pasar** (Flask)
```bash
cd deployment

# Buat & aktifkan virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# Install dependensi
pip install -r requirements.txt

# Jalankan server Flask
python app.py
```
Buka browser dan akses **`http://127.0.0.1:5000`**.

#### Endpoint API
| Method | Endpoint | Parameter / Body | Deskripsi |
| :---: | :--- | :--- | :--- |
| `GET` | `/` | — | Halaman utama dashboard **Papan Pasar** |
| `GET` | `/api/commodities` | — | Daftar 10 komoditas |
| `GET` | `/api/overview` | — | Ringkasan harga terakhir + prediksi H+7 Optimized |
| `GET` | `/api/history` | `?commodity=Beras&days=90` | Histori harga aktual `N` hari terakhir |
| `GET` | `/api/predict/full` | `?commodity=Beras` | Histori + seluruh horizon & model (Baseline & Optimized) |
| `POST` | `/api/predict` | `{"commodity":"Beras","horizon":7,"model_type":"optimized"}` | Prediksi untuk 1 kombinasi spesifik |

> Panduan teknis lengkap deployment tersedia di [`deployment/README.md`](deployment/README.md).

### 3. Menjalankan Notebook Eksperimen
Buka **`skripsi_tcn_notebook_refactored3.ipynb`** menggunakan Jupyter Notebook atau VS Code, lalu sesuaikan path `ROOT` jika diperlukan.

---

## Lingkungan Eksperimen (Training)

- **Hardware:** ASUS TUF Gaming FA506IV · AMD Ryzen 7 4800H · RAM 32 GB · NVIDIA GeForce RTX 2060 (6 GB VRAM)
- **OS & Tools:** Windows 11 · VS Code + Jupyter Notebook
- **Library Utama:** PyTorch `2.9.1+cu130`, NumPy `2.2.6`, Pandas `2.3.3`, Scikit-learn `1.7.2`, SciPy `1.15.3`, Joblib `1.5.3`, Matplotlib `3.10.8`, Optuna

---

## Catatan

- **Model Baseline di `deployment/models/`:** 30 file `tcn_optimized_*.pth` di `deployment/models/` sudah identik dengan hasil final di `model/`. Jika ingin menyamakan 30 file `tcn_baseline_*.pth` dengan run final (`refactored3`), salin `model/tcn_baseline_*.pth` ke `deployment/models/`.
- **Styling Offline:** `Chart.js` dimuat secara lokal (`deployment/static/chart.min.js`), sedangkan Tailwind CSS dimuat melalui CDN sehingga koneksi internet disarankan saat membuka UI pertama kali.

---

## Sitasi

```bibtex
@thesis{nurdiansyah2026tcn,
  author      = {Titis Fajar Nurdiansyah},
  title       = {Temporal Convolutional Network Based on Time Series Data Analysis for Food Price Prediction in the East Java Modern Market},
  type        = {Undergraduate Thesis},
  institution = {Universitas Pembangunan Nasional ``Veteran'' Jawa Timur},
  address     = {Surabaya, Indonesia},
  year        = {2026}
}
```

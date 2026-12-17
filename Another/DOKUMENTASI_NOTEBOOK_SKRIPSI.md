# Dokumentasi Notebook Skripsi TCN
## Prediksi Harga Pangan Jawa Timur dengan Deep Learning

**Dibuat untuk:** Fajar (NIM: 22081010086)  
**Program:** Teknik Informatika, UPN Veteran Jawa Timur  
**Tanggal:** 30 Juni 2025  
**Status:** ✅ Siap untuk BAB 4 Pembahasan Skripsi

---

## 📋 DAFTAR ISI

1. [Ringkasan Perubahan](#ringkasan-perubahan)
2. [Struktur Notebook (BAB 4)](#struktur-notebook-bab-4)
3. [Feature Engineering (15 Fitur)](#feature-engineering-15-fitur)
4. [Removed Components](#removed-components)
5. [New Features Added](#new-features-added)
6. [Folder Structure](#folder-structure)
7. [Running Instructions](#running-instructions)

---

## ✨ RINGKASAN PERUBAHAN

### ✅ Sudah Dilakukan:

| # | Requirement | Status | Keterangan |
|---|-------------|--------|-----------|
| 1 | Feature Engineering → 15 fitur | ✅ | Pair_Price + 14 fitur (lag, MA, EMA, temporal) |
| 2 | Hapus LSTM | ✅ | Hanya TCN Baseline + TCN Optimized |
| 3 | Optuna Visualizations | ✅ | 4 interactive plots (optimization history, importance, dll) |
| 4 | Folder baru | ✅ | Struktur: `F:\SKRIPSI BANGET!!\...\tcn_project_2\` |
| 5 | Section names BAB 4 | ✅ | 4.1 - 4.12 sesuai materi pembahasan |
| 6 | Model siap deploy | ✅ | .pth weights + scalers + metadata JSON |

---

## 📊 STRUKTUR NOTEBOOK (BAB 4)

Notebook dibagi menjadi **12 section utama** yang sesuai dengan struktur BAB 4 skripsi:

### **4.1 Konfigurasi & Setup**
- Import semua library (PyTorch, Optuna, scikit-learn, dll)
- Path configuration untuk folder baru: `data/raw`, `data/processed`, `results/eda`, `results/models`, `results/optuna`, `results/predictions`
- Global hyperparameters & constants
- Matplotlib style configuration

**Output:**
- ✓ Struktur folder lengkap
- ✓ Matplotlib styling untuk skripsi
- ✓ Verifikasi PyTorch device

---

### **4.2 Data Loading & EDA Ringkas**
- Load raw CSV dari `data/raw/`
- Exploratory Data Analysis: statistik deskriptif, missing values, range tanggal
- Visualisasi time series untuk 10 komoditas (scatter plot 5×2)

**Output:**
- 📊 `01_time_series_all_commodities.png` — time series semua komoditas 2017-2025
- 📈 Descriptive statistics by commodity

---

### **4.3 Data Cleaning**
Tiga langkah pembersihan:

1. **Imputation** — Forward-fill & backward-fill untuk missing values
2. **Outlier detection & capping** — IQR method (multiplier=1.5)
3. **Temporal validation** — Ensure no duplicate dates per commodity

**Output:**
- 🔄 `cleaned_data.csv` — data yang sudah dibersihkan

---

### **4.4 Feature Engineering — 15 Fitur Temporal & Multivariat**

#### A. Fitur Univariat (14 fitur):

| Tipe | Fitur | Formula/Deskripsi |
|------|-------|------------------|
| **Original** | Price | $P_t$ (harga original) |
| **Lag (5)** | Lag_1, Lag_3, Lag_7, Lag_14, Lag_30 | $P_{t-n}$ untuk n=[1,3,7,14,30] |
| **Moving Avg (3)** | MA_7, MA_14, MA_30 | $\frac{1}{n}\sum_{i=0}^{n-1}P_{t-i}$ |
| **Exp Moving Avg (3)** | EMA_7, EMA_14, EMA_30 | $\alpha P_t + (1-\alpha) EMA_{t-1}$ dengan α=2/(n+1) |
| **Temporal (2)** | sin_Day, cos_Day | $\sin(2\pi d/365)$, $\cos(2\pi d/365)$ — day of year encoding |

#### B. Fitur Multivariat (1 fitur):

| Fitur | Deskripsi | Metode |
|-------|-----------|--------|
| **Pair_Price** | Harga komoditas terkorelasi tertinggi | Correlation matrix (hanya data training) |

**Total: 15 input features + 1 target (Price)**

**Output:**
- 📄 `featured_data.csv` — dataset dengan 15 fitur
- 📊 `02_pair_price_validation.png` — correlation validation plots (5×2 scatter)

---

### **4.5 Data Preparation — Scaling & Sliding Windows**

1. **MinMaxScaler** — Fitted pada training data saja (0, 1 range)
2. **Train/Val/Test Split** — 70% / 15% / 15%
3. **Sliding Windows** — Input window = 30 hari, output horizon = [7, 15, 30] hari
4. **PyTorch Tensors** — Konversi ke tensor untuk deep learning

**Output:**
- 💾 `scalers_dict.pkl` — scalers untuk inverse transform

---

### **4.6 Arsitektur Model TCN**

**Temporal Convolutional Network** terdiri dari:

```
Input (30 days × 15 features)
    ↓
TCNBlock_1 (dilation=1)
    ↓
TCNBlock_2 (dilation=2)
    ├─ Causal Conv1d (kernel_size, dilation)
    ├─ Causal Conv1d (kernel_size, dilation)
    └─ Residual connection
    ↓
TCNBlock_N (dilation=2^(n-1))
    ↓
FC Layer (num_filters → 1)
    ↓
Output (1 price prediction)
```

**Komponen:**
- ✅ Causal Convolution — no information leakage dari future
- ✅ Dilated Convolutions — exponential receptive field
- ✅ Residual Connections — better gradient flow
- ✅ Dropout Regularization — prevent overfitting

**Hyperparameter yang dioptimasi:**

| Parameter | Default | Search Space |
|-----------|---------|---|
| num_filters | 64 | [32, 64, 128, 256] |
| kernel_size | 3 | [2, 3, 4, 5] |
| num_layers | 2 | [1, 2, 3, 4] |
| dropout | 0.2 | [0.1, 0.5] |
| learning_rate | 0.001 | [1e-4, 1e-2] log scale |

---

### **4.7 TCN Baseline Training**

Melatih TCN dengan **hyperparameter default** untuk baseline comparison.

- **Epochs:** 150 (dengan early stopping, patience=20)
- **Batch size:** 32
- **Optimizer:** Adam
- **Loss:** MSE

Dijalankan untuk **semua 10 komoditas × 3 horizons = 30 model baseline**.

**Output:**
- 📈 `baseline_history[commodity][horizon]` — train/val loss curves
- 💾 Model weights stored in memory

---

### **4.8 Bayesian Optimization dengan Optuna**

Menggunakan **Tree-structured Parzen Estimator (TPE)** untuk mencari hyperparameter optimal.

- **n_trials:** 50 per (commodity, horizon)
- **Sampler:** TPESampler (Bayesian)
- **Pruner:** MedianPruner (early termination)
- **Objective:** Minimize validation MSE loss

**Process:**
1. Suggest hyperparameters dari search space
2. Build & train TCN model
3. Evaluate pada validation set
4. Prune trials yang tidak promising
5. Return best parameters

Dijalankan untuk **semua 10 komoditas × 3 horizons = 30 optimization studies**.

**Output:**
- 📊 `optuna_studies[commodity][horizon]` — Optuna study object
- 🔍 `best_optuna_params[commodity][horizon]` — best hyperparameters

---

### **4.9 Final Model Training**

Melatih ulang TCN dengan **best hyperparameters dari Optuna**.

- **Epochs:** 200 (lebih banyak dari baseline)
- **Batch size:** 32
- **Learning rate:** Dari best_params['learning_rate']
- **Early stopping:** patience=20

Menghasilkan **30 final TCN models** (10 commodities × 3 horizons) siap deployment.

**Output:**
- 💾 Model weights (.pth files)
- 📝 Training history (train/val losses)

---

### **4.10 Evaluasi pada Test Set**

Mengevaluasi semua model pada **test set yang belum dilihat** (15% data terakhir).

**Metrics yang dihitung:**
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)
- **MAPE** (Mean Absolute Percentage Error)

**Process:**
1. Create sliding windows pada test data
2. Predict menggunakan final model
3. Inverse transform dari normalized → original price scale
4. Hitung metrics

**Output:**
- 📊 `results_df` DataFrame dengan hasil evaluasi
- 📈 Average metrics by model type

---

### **4.11 Optuna Visualizations**

**4 interactive plots** untuk analisis hyperparameter optimization:

#### 1. **Optimization History Plot**
```
File: 01_optimization_history_{commodity}_H{horizon}.html
Menunjukkan: Nilai objective function setiap trial → convergence
```

#### 2. **Hyperparameter Importance Plot**
```
File: 02_param_importance_{commodity}_H{horizon}.html
Menunjukkan: Kontribusi setiap hyperparameter terhadap objective
```

#### 3. **Parallel Coordinate Plot**
```
File: 03_parallel_coordinate_{commodity}_H{horizon}.html
Menunjukkan: Relasi multi-dimensi antar hyperparameters
```

#### 4. **Slice Plot**
```
File: 04_slice_plot_{commodity}_H{horizon}.html
Menunjukkan: Influence setiap hyperparameter secara individual
```

#### 5. **Trials Summary CSV**
```
File: trials_summary_{commodity}_H{horizon}.csv
Berisi: Detail setiap trial (params, value, state, dll)
```

**Metrik Tambahan yang di-log:**
- ✅ Total trials: N
- ✅ Completed trials: N
- ✅ Pruned trials: N
- ✅ Best trial number: N
- ✅ Best value: 0.00XXXX

---

### **4.12 Model Deployment & Final Artifacts**

Menyiapkan model untuk production deployment.

**Artifacts yang disimpan:**

1. **Model Weights** (.pth files)
   ```
   tcn_optimized_{commodity}_H{horizon}.pth
   ```

2. **Scalers** (pickle)
   ```
   scalers_dict.pkl
   ```

3. **Deployment Metadata** (JSON)
   ```json
   {
     "commodity": {
       "horizon": {
         "model_path": "...",
         "best_params": {...},
         "architecture": {
           "input_size": 15,
           "output_size": 1,
           "input_window": 30,
           "feature_names": [...]
         },
         "training_info": {
           "epochs_trained": 150,
           "best_val_loss": 0.00XX
         }
       }
     }
   }
   ```

4. **Results Summary** (CSV)
   ```
   test_results_summary.csv
   ```

---

## 📂 FOLDER STRUCTURE

```
F:\SKRIPSI BANGET!!\BISMILLLAH\CODING FIX\tcn_project_2\
├── data/
│   ├── raw/
│   │   └── harga_10komoditas_2017-2025-1.csv
│   └── processed/
│       ├── cleaned_data.csv
│       ├── featured_data.csv
│       └── scalers_dict.pkl
├── results/
│   ├── eda/
│   │   ├── 01_time_series_all_commodities.png
│   │   └── 02_pair_price_validation.png
│   ├── models/
│   │   ├── tcn_optimized_*.pth (30 files)
│   │   ├── deployment_info.json
│   │   └── scalers_dict.pkl
│   ├── optuna/
│   │   ├── 01_optimization_history_*.html
│   │   ├── 02_param_importance_*.html
│   │   ├── 03_parallel_coordinate_*.html
│   │   ├── 04_slice_plot_*.html
│   │   └── trials_summary_*.csv
│   └── predictions/
│       └── test_results_summary.csv
└── skripsi_tcn_notebook.ipynb
```

---

## 🚀 RUNNING INSTRUCTIONS

### 1. **Prepare Environment**
```bash
pip install torch torchvision torchaudio
pip install optuna scikit-learn pandas numpy matplotlib seaborn
```

### 2. **Update Path Configuration**
Di cell **4.1**, update path sesuai dengan folder Anda:
```python
ROOT = r'F:\SKRIPSI BANGET!!\BISMILLLAH\CODING FIX\tcn_project_2\'
```

### 3. **Ensure CSV File Exists**
File harus ada di:
```
F:\SKRIPSI BANGET!!\BISMILLLAH\CODING FIX\tcn_project_2\data\raw\harga_10komoditas_2017-2025-1.csv
```

### 4. **Run Notebook**
```bash
jupyter notebook skripsi_tcn_notebook.ipynb
```

### 5. **Expected Runtime**
- **4.1 - 4.5** (Setup → Feature Engineering): ~5-10 menit
- **4.6** (Model Architecture): ~30 detik
- **4.7** (TCN Baseline): ~30 menit (untuk semua commodities)
- **4.8** (Optuna Optimization): ~2-3 jam (50 trials × 30 models)
- **4.9** (Final Training): ~30 menit
- **4.10** (Evaluation): ~5 menit
- **4.11** (Visualizations): ~5 menit
- **4.12** (Deployment): ~2 menit

**Total estimated time: 3-4 jam**

---

## 📝 REMOVED COMPONENTS

Komponen yang dihapus dari notebook original:

1. ❌ **LSTM Model** — Semua code related to LSTM, including:
   - LSTM architecture definition
   - LSTM baseline training
   - LSTM optimization
   - LSTM evaluation

2. ❌ **LSTM vs TCN Comparison** — Section perbandingan diubah menjadi TCN Baseline vs TCN Optimized

3. ❌ **Old Feature Engineering** — 8 fitur lama dihapus dan diganti dengan 15 fitur baru

---

## ✨ NEW FEATURES ADDED

### 1. **Enhanced Feature Engineering**
- ✅ Lag features: 1, 3, 7, 14, 30 hari
- ✅ Moving averages: 7, 14, 30 hari
- ✅ Exponential moving averages: 7, 14, 30 hari
- ✅ Temporal encoding: sin(day), cos(day)
- ✅ Multivariate: Pair_Price (correlation-based)

**Total: 15 features** (up dari 8)

### 2. **Comprehensive Optuna Visualizations**
- ✅ Interactive HTML plots (4 types)
- ✅ Trials summary CSV
- ✅ Optimization metrics logging

### 3. **Better Documentation**
- ✅ Section naming sesuai BAB 4 skripsi
- ✅ Detailed docstrings untuk setiap function
- ✅ Mathematical formulas untuk fitur engineering
- ✅ Architecture diagrams

### 4. **Production-Ready Deployment**
- ✅ Model weights export (.pth)
- ✅ Deployment metadata (JSON)
- ✅ Scaler export (pickle)
- ✅ Complete artifact preservation

---

## 💡 TIPS UNTUK BAB 4 SKRIPSI

### **Setiap section notebook langsung bisa jadi sub-bab di skripsi:**

1. **BAB 4.1** — Copy methodology dari cell markdown 4.1
2. **BAB 4.2** — Tambahkan EDA visualizations dari `results/eda/`
3. **BAB 4.3** — Copy data cleaning methodology
4. **BAB 4.4** — Copy feature engineering methodology + formula
5. **BAB 4.5** — Describe preparation method (scaling, splitting)
6. **BAB 4.6** — Copy TCN architecture explanation + formula
7. **BAB 4.7-4.8** — Explain training & optimization procedure
8. **BAB 4.9-4.10** — Present results in tables (copy dari DataFrame)
9. **BAB 4.11** — Embed screenshot dari Optuna visualizations
10. **BAB 4.12** — List deployment artifacts

### **Code Blocks untuk Skripsi:**
- Setiap function penting bisa dimasukkan ke **Lampiran** (Appendix)
- Gunakan line numbers untuk referencing
- Format: Courier New, 10pt, left-aligned

---

## 🐛 TROUBLESHOOTING

### **Issue: "File not found: harga_10komoditas_2017-2025-1.csv"**
**Solution:** Pastikan CSV ada di `data/raw/` folder dengan nama yang exact

### **Issue: "CUDA out of memory"**
**Solution:** Kurangi BATCH_SIZE dari 32 → 16 di cell 4.1

### **Issue: "Optuna optimization takes too long"**
**Solution:** Kurangi OPTUNA_N_TRIALS dari 50 → 30 di cell 4.1

### **Issue: "Model not improving after many epochs"**
**Solution:** Ini normal, early stopping akan berhenti dengan patience=20

---

## 📞 NEXT STEPS

1. ✅ Run notebook cell by cell
2. ✅ Check semua artifacts di `results/` folder
3. ✅ Review Optuna HTML visualizations
4. ✅ Prepare results tables untuk skripsi BAB 4
5. ✅ Screenshot/embed key visualizations
6. ✅ Write methodology description untuk setiap section
7. ✅ Create final report & presentation

---

## 📖 REFERENCES

**Libraries Used:**
- PyTorch: https://pytorch.org/
- Optuna: https://optuna.org/
- scikit-learn: https://scikit-learn.org/

**Architecture:**
- Bai et al. (2018) "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling"
- van den Oord et al. (2016) "WaveNet: A Generative Model for Raw Audio"

---

**Status:** ✅ Ready for BAB 4 Pembahasan  
**Last Updated:** 30 Juni 2025  
**Version:** 1.0 Skripsi

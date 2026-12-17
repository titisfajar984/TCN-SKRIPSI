# 🎓 QUICK REFERENCE — Notebook Skripsi TCN

## ✨ APA YANG SUDAH DIUBAH?

### 1️⃣ **Feature Engineering: 8 fitur → 15 fitur**

```python
# BEFORE (8 fitur):
# Price, Lag_1, Lag_7, MA_7, Momentum, Sin_DoW, Cos_DoW, Pair_Price

# AFTER (15 fitur):
FEATURE_COLS = [
    'Price',                                           # 1 fitur
    'Lag_1', 'Lag_3', 'Lag_7', 'Lag_14', 'Lag_30',   # 5 lag features
    'MA_7', 'MA_14', 'MA_30',                          # 3 MA features
    'EMA_7', 'EMA_14', 'EMA_30',                       # 3 EMA features
    'sin_Day', 'cos_Day',                              # 2 temporal features
    'Pair_Price'                                       # 1 multivariate feature
]
```

### 2️⃣ **Hapus LSTM → Hanya TCN**

```
BEFORE:
├── TCN Baseline
├── TCN Optimized
├── LSTM Baseline          ❌ DIHAPUS
└── LSTM Optimized         ❌ DIHAPUS

AFTER:
├── TCN Baseline
└── TCN Optimized
```

### 3️⃣ **Tambah Optuna Visualizations**

| Visualisasi | File | Type |
|---|---|---|
| Optimization History | `01_optimization_history_*.html` | Interactive plot |
| Param Importance | `02_param_importance_*.html` | Bar chart |
| Parallel Coordinate | `03_parallel_coordinate_*.html` | Line plot |
| Slice Plot | `04_slice_plot_*.html` | Grid plot |
| Trials Summary | `trials_summary_*.csv` | Data table |

### 4️⃣ **Folder Baru untuk Results**

```
tcn_project_2/
├── data/
│   ├── raw/          → harga_10komoditas_2017-2025-1.csv
│   └── processed/    → cleaned_data.csv, featured_data.csv, scalers_dict.pkl
└── results/
    ├── eda/          → time series & pair price plots
    ├── models/       → .pth weights + deployment_info.json
    ├── optuna/       → interactive visualizations (.html + .csv)
    └── predictions/  → test_results_summary.csv
```

### 5️⃣ **Section Names: BAB 4 Skripsi**

```
4.1  Konfigurasi & Setup
4.2  Data Loading & EDA Ringkas
4.3  Data Cleaning
4.4  Feature Engineering (15 fitur)
4.5  Data Preparation
4.6  Arsitektur Model TCN
4.7  TCN Baseline Training
4.8  Bayesian Optimization (Optuna)
4.9  Final Model Training
4.10 Evaluasi pada Test Set
4.11 Optuna Visualizations
4.12 Model Deployment & Artifacts
```

### 6️⃣ **Model Siap Deploy**

**Output:**
- ✅ `tcn_optimized_{commodity}_H{horizon}.pth` — Model weights (×30)
- ✅ `deployment_info.json` — Metadata (best params, architecture, dll)
- ✅ `scalers_dict.pkl` — Scalers untuk preprocessing
- ✅ `test_results_summary.csv` — Results table

---

## 📊 FEATURE ENGINEERING DETAIL

### Univariat Features (14):

| Kategori | Fitur | Meaning |
|----------|-------|---------|
| **Original (1)** | Price | Current price |
| **Lag (5)** | Lag_1, Lag_3, Lag_7, Lag_14, Lag_30 | Historical prices: 1, 3, 7, 14, 30 days ago |
| **MA (3)** | MA_7, MA_14, MA_30 | Simple moving average (7, 14, 30 days) |
| **EMA (3)** | EMA_7, EMA_14, EMA_30 | Exponential MA (α=2/(n+1)) |
| **Temporal (2)** | sin_Day, cos_Day | Day-of-year cyclical encoding |

### Multivariate Feature (1):

| Fitur | Method |
|-------|--------|
| **Pair_Price** | Harga komoditas dengan correlation tertinggi (computed dari training data only) |

---

## 🔧 HYPERPARAMETERS YANG DIOPTIMASI

**Optuna Search Space:**

```python
num_filters    ∈ {32, 64, 128, 256}
kernel_size    ∈ {2, 3, 4, 5}
num_layers     ∈ [1, 4]
dropout        ∈ [0.1, 0.5]
learning_rate  ∈ [1e-4, 1e-2] (log scale)
```

**Optimization Settings:**
- Sampler: TPESampler (Bayesian Optimization)
- Pruner: MedianPruner (early termination)
- n_trials: 50 per (commodity, horizon)
- Objective: Minimize validation MSE

---

## 🚀 QUICK START

### Step 1: Install Dependencies
```bash
pip install torch optuna scikit-learn pandas numpy matplotlib seaborn
```

### Step 2: Update Path
Di cell 4.1, update:
```python
ROOT = r'F:\SKRIPSI BANGET!!\...\tcn_project_2\'
```

### Step 3: Ensure CSV File
```
F:\SKRIPSI BANGET!!\...\tcn_project_2\data\raw\harga_10komoditas_2017-2025-1.csv
```

### Step 4: Run Notebook
```bash
jupyter notebook skripsi_tcn_notebook.ipynb
```

### Estimated Runtime:
- Setup → Feature Engineering: 5-10 min
- TCN Baseline: 30 min
- Optuna Optimization: 2-3 hours ⏱️
- Final Training: 30 min
- Evaluation & Visualizations: 10 min
- **Total: ~3-4 hours**

---

## 📈 EXPECTED OUTPUTS

### Data Files:
```
✓ cleaned_data.csv
✓ featured_data.csv
✓ scalers_dict.pkl
```

### Model Files:
```
✓ tcn_optimized_Beras_IR64_H7.pth
✓ tcn_optimized_Beras_IR64_H15.pth
✓ tcn_optimized_Beras_IR64_H30.pth
... (30 total: 10 commodities × 3 horizons)
```

### Visualizations:
```
✓ 01_time_series_all_commodities.png
✓ 02_pair_price_validation.png
✓ 01_optimization_history_*.html (×30)
✓ 02_param_importance_*.html (×30)
✓ 03_parallel_coordinate_*.html (×30)
✓ 04_slice_plot_*.html (×30)
```

### Metadata:
```
✓ deployment_info.json
✓ test_results_summary.csv
✓ trials_summary_*.csv (×30)
```

---

## 💡 TIPS UNTUK BAB 4 PEMBAHASAN

### Copy langsung ke skripsi:

1. **Methodology** → Markdown cells di notebook punya penjelasan lengkap
2. **Visualizations** → Semua PNG & interactive plot udah di `results/eda/`
3. **Results Tables** → DataFrame bisa di-export jadi table format
4. **Code** → Setiap section bisa masuk Lampiran (A, B, C, dll)

### Format untuk skripsi:
- Font: Times New Roman 12pt
- Code font: Courier New 10pt
- Figures: 3-4 inci lebar, centered
- Tables: Left-aligned, dengan lines

---

## 🎯 MAIN DIFFERENCES vs ORIGINAL

| Aspek | Original (8 fitur) | Skripsi (15 fitur) |
|-------|---|---|
| Features | Price, Lag_1, Lag_7, MA_7, Momentum, Sin_DoW, Cos_DoW, Pair_Price | Price, Lag_[1,3,7,14,30], MA_[7,14,30], EMA_[7,14,30], sin_Day, cos_Day, Pair_Price |
| Models | TCN + LSTM | TCN only |
| Optimizations | TCN & LSTM | TCN only |
| Visualizations | Basic plots | Interactive Optuna plots + CSV |
| Folder Structure | Mixed | Organized (data/results/eda/models/optuna/predictions) |
| Section Names | Generic | BAB 4.1-4.12 (skripsi format) |
| Deployment | Manual | Complete metadata + JSON |

---

## ✅ CHECKLIST BEFORE RUNNING

- [ ] CSV file di `data/raw/`
- [ ] PyTorch installed
- [ ] Optuna installed
- [ ] scikit-learn installed
- [ ] ROOT path sudah diupdate
- [ ] Cukup disk space (~5GB untuk hasil)
- [ ] GPU available (recommended, tapi CPU juga bisa)

---

## 📞 IF SOMETHING GOES WRONG

| Error | Solution |
|-------|----------|
| `FileNotFoundError: harga_10komoditas...` | CSV path salah di cell 4.1 |
| `CUDA out of memory` | Kurangi BATCH_SIZE ke 16 |
| `Optuna too slow` | Kurangi OPTUNA_N_TRIALS ke 30 |
| `Early stopping at epoch X` | Normal! Berarti validation loss tidak improve |
| `Empty DataFrame` | Check missing values di cleaned_data |

---

## 🎓 READY FOR BAB 4?

✅ Notebook structure sesuai BAB 4 skripsi  
✅ 15 fitur engineered dengan formula lengkap  
✅ TCN architecture detailed dan explained  
✅ Optuna visualizations interactive  
✅ Model deployment complete  
✅ Results siap untuk tables & figures  

**Next step: Run notebook → Organize results → Write BAB 4! 🚀**

---

**File:** skripsi_tcn_notebook.ipynb  
**Version:** 1.0  
**Created:** 30 Juni 2025  
**Status:** ✅ Ready for thesis

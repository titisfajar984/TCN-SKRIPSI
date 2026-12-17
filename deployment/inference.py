"""
inference.py
=============
Modul inti untuk preprocessing data & menjalankan prediksi harga komoditas
menggunakan model TCN yang sudah dilatih (hasil ekspor dari notebook skripsi).

Alur:
1. Muat data historis harga (CSV) -> filter per komoditas
2. Bangun 15 fitur (lag, MA, EMA, seasonal sin/cos, rolling std) - IDENTIK
   dengan proses feature engineering di notebook (BAB 4.4.2)
3. Ambil 60 hari terakhir (INPUT_WINDOW) sebagai input model
4. Scaling menggunakan scaler yang sama persis dengan saat training
5. Jalankan model TCN sesuai horizon & tipe model yang diminta
6. Inverse-transform hasil prediksi (scaled -> harga asli Rupiah)

PENTING: Jangan ubah urutan/isi FEATURE_COLS tanpa melatih ulang model,
karena urutan kolom pada tensor input HARUS sama dengan saat training.
"""

import os
import json
import pickle
import threading

import numpy as np
import pandas as pd
import torch

from tcn_model import TCNModel

# ------------------------------------------------------------------
# PATH & KONFIGURASI
# ------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR  = os.path.join(BASE_DIR, 'models')
SCALERS_DIR = os.path.join(BASE_DIR, 'scalers')
CONFIG_DIR  = os.path.join(BASE_DIR, 'config')
DATA_DIR    = os.path.join(BASE_DIR, 'data')

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

with open(os.path.join(CONFIG_DIR, 'model_config.json'), encoding='utf-8') as f:
    MODEL_CONFIG = json.load(f)

with open(os.path.join(CONFIG_DIR, 'best_hyperparams.json'), encoding='utf-8') as f:
    BEST_HYPERPARAMS = json.load(f)

FEATURE_COLS  = MODEL_CONFIG['feature_cols']
TARGET_COL    = MODEL_CONFIG['target_col']
INPUT_WINDOW  = MODEL_CONFIG['input_window']
HORIZONS      = MODEL_CONFIG['horizons']
COMMODITIES   = MODEL_CONFIG['commodities']
NUM_FEATURES  = MODEL_CONFIG['num_features']

_TARGET_IDX = FEATURE_COLS.index(TARGET_COL)

TCN_BASELINE_PARAMS = {'num_filters': 64, 'kernel_size': 3, 'num_layers': 3, 'dropout': 0.2}
MODEL_TYPES = ['baseline', 'optimized']

_model_cache = {}
_scaler_cache = {}
_df_raw_cache = None
_lock = threading.Lock()


# ------------------------------------------------------------------
# 1) FEATURE ENGINEERING - HARUS IDENTIK DENGAN NOTEBOOK BAB 4.4.2
# ------------------------------------------------------------------
def create_features(group: pd.DataFrame) -> pd.DataFrame:
    group = group.sort_values('Date').copy()
    for lag in [1, 3, 7, 14, 30]:
        group[f'Lag_{lag}'] = group['Price'].shift(lag)
    for w in [7, 14, 30]:
        group[f'MA_{w}'] = group['Price'].rolling(window=w).mean()
    for w in [7, 14, 30]:
        group[f'EMA_{w}'] = group['Price'].ewm(span=w, adjust=False).mean()
    day_of_year = group['Date'].dt.dayofyear
    group['Sin_Day'] = np.sin(2 * np.pi * day_of_year / 365.25)
    group['Cos_Day'] = np.cos(2 * np.pi * day_of_year / 365.25)
    group['STD_7'] = group['Price'].rolling(window=7).std()
    return group


def _find_data_file():
    for name in os.listdir(DATA_DIR):
        if name.lower().endswith('.csv'):
            return os.path.join(DATA_DIR, name)
    raise FileNotFoundError(
        f"Tidak ditemukan file CSV di {DATA_DIR}. Salin dataset harga historis ke folder ini."
    )


def _load_raw_data() -> pd.DataFrame:
    global _df_raw_cache
    if _df_raw_cache is None:
        path = _find_data_file()
        df = pd.read_csv(path)
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values(['Commodity', 'Date']).reset_index(drop=True)
        _df_raw_cache = df
    return _df_raw_cache


def refresh_data_cache():
    global _df_raw_cache
    _df_raw_cache = None
    _load_raw_data()


def get_commodity_history(commodity: str, last_n_days: int = 90) -> pd.DataFrame:
    df = _load_raw_data()
    hist = df[df['Commodity'] == commodity].sort_values('Date').tail(last_n_days)
    return hist[['Date', 'Price']].reset_index(drop=True)


def get_all_latest_prices() -> dict:
    """Harga terakhir + harga 1 hari sebelumnya untuk semua komoditas (buat ticker/overview)."""
    df = _load_raw_data()
    result = {}
    for c in COMMODITIES:
        sub = df[df['Commodity'] == c].sort_values('Date').tail(2)
        if sub.empty:
            continue
        latest = float(sub['Price'].iloc[-1])
        prev = float(sub['Price'].iloc[-2]) if len(sub) > 1 else latest
        result[c] = {
            'latest_price': latest,
            'prev_price': prev,
            'change_pct': round((latest - prev) / prev * 100, 2) if prev else 0.0,
            'last_date': sub['Date'].iloc[-1].strftime('%Y-%m-%d'),
        }
    return result


def _build_latest_features(commodity: str):
    df = _load_raw_data()
    group = df[df['Commodity'] == commodity].copy()
    if group.empty:
        raise ValueError(f"Komoditas tidak dikenali: {commodity}")

    feat = create_features(group)
    feat = feat.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    if len(feat) < INPUT_WINDOW:
        raise ValueError(
            f"Data historis untuk '{commodity}' tidak cukup "
            f"(butuh minimal {INPUT_WINDOW} baris valid, tersedia {len(feat)})."
        )

    last_window = feat[FEATURE_COLS].tail(INPUT_WINDOW).values
    last_date = feat['Date'].iloc[-1]
    return last_window, last_date


# ------------------------------------------------------------------
# 2) LOAD MODEL & SCALER (dengan cache)
# ------------------------------------------------------------------
def _get_scaler(horizon, commodity):
    key = horizon
    if key not in _scaler_cache:
        path = os.path.join(SCALERS_DIR, f'scalers_h{horizon}.pkl')
        if not os.path.exists(path):
            raise FileNotFoundError(f"Scaler tidak ditemukan: {path}")
        with open(path, 'rb') as f:
            _scaler_cache[key] = pickle.load(f)
    return _scaler_cache[key][commodity]


def _get_model(horizon, commodity, model_type='optimized'):
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type harus salah satu dari {MODEL_TYPES}, dapat '{model_type}'.")

    key = (horizon, commodity, model_type)
    if key not in _model_cache:
        with _lock:
            if key not in _model_cache:
                safe = commodity.replace(' ', '_').lower()
                path = os.path.join(MODELS_DIR, f'tcn_{model_type}_h{horizon}_{safe}.pth')
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Model tidak ditemukan: {path}")

                if model_type == 'baseline':
                    params = TCN_BASELINE_PARAMS
                else:
                    params = BEST_HYPERPARAMS[str(horizon)][commodity] \
                        if str(horizon) in BEST_HYPERPARAMS else BEST_HYPERPARAMS[horizon][commodity]

                model = TCNModel(NUM_FEATURES, horizon, **params)
                state_dict = torch.load(path, map_location=DEVICE, weights_only=True)
                model.load_state_dict(state_dict)
                model.to(DEVICE)
                model.eval()
                _model_cache[key] = model
    return _model_cache[key]


def preload_all_models():
    loaded = 0
    for h in HORIZONS:
        for c in COMMODITIES:
            for mt in MODEL_TYPES:
                try:
                    _get_model(h, c, mt)
                    _get_scaler(h, c)
                    loaded += 1
                except FileNotFoundError as e:
                    print(f"[WARNING] {e}")
    print(f"[inference] {loaded} kombinasi model & scaler berhasil di-preload.")


# ------------------------------------------------------------------
# 3) PREDIKSI
# ------------------------------------------------------------------
def predict(commodity: str, horizon: int, model_type: str = 'optimized') -> dict:
    if commodity not in COMMODITIES:
        raise ValueError(f"Komoditas '{commodity}' tidak dikenali. Pilihan: {COMMODITIES}")
    if horizon not in HORIZONS:
        raise ValueError(f"Horizon {horizon} tidak didukung. Pilihan: {HORIZONS}")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"model_type '{model_type}' tidak dikenali. Pilihan: {MODEL_TYPES}")

    scaler = _get_scaler(horizon, commodity)
    model = _get_model(horizon, commodity, model_type)

    raw_window, last_date = _build_latest_features(commodity)
    scaled_window = scaler.transform(raw_window)

    x = torch.FloatTensor(scaled_window).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        y_scaled = model(x).cpu().numpy().flatten()

    dummy = np.zeros((len(y_scaled), NUM_FEATURES))
    dummy[:, _TARGET_IDX] = y_scaled
    y_actual = scaler.inverse_transform(dummy)[:, _TARGET_IDX]

    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    predictions = [
        {'day': i + 1, 'date': d.strftime('%Y-%m-%d'), 'price': round(float(p), 2)}
        for i, (d, p) in enumerate(zip(future_dates, y_actual))
    ]

    return {
        'commodity': commodity,
        'horizon': horizon,
        'model_type': model_type,
        'last_actual_date': last_date.strftime('%Y-%m-%d'),
        'predictions': predictions,
    }


def predict_full(commodity: str) -> dict:
    """Jalankan SEMUA kombinasi horizon x tipe model untuk satu komoditas sekaligus.
    Dipakai dashboard supaya user bisa pindah tab horizon/model tanpa request baru.

    Returns
    -------
    {
      "commodity": ...,
      "last_actual_date": ...,
      "history": [...],
      "results": {
        "7":  {"baseline": {...}, "optimized": {...}},
        "15": {"baseline": {...}, "optimized": {...}},
        "30": {"baseline": {...}, "optimized": {...}},
      }
    }
    """
    history = get_commodity_history(commodity, last_n_days=90)
    results = {}
    last_actual_date = None

    for h in HORIZONS:
        results[str(h)] = {}
        for mt in MODEL_TYPES:
            try:
                r = predict(commodity, h, mt)
                results[str(h)][mt] = r
                last_actual_date = r['last_actual_date']
            except FileNotFoundError as e:
                results[str(h)][mt] = {'error': str(e)}

    return {
        'commodity': commodity,
        'last_actual_date': last_actual_date,
        'history': [
            {'date': row.Date.strftime('%Y-%m-%d'), 'price': float(row.Price)}
            for row in history.itertuples()
        ],
        'results': results,
    }


def predict_overview() -> dict:
    """Ringkasan cepat untuk grid overview 10 komoditas: harga terakhir + prediksi
    Optimized H+7 (horizon terpendek, paling relevan buat 'sekilas pandang')."""
    latest_prices = get_all_latest_prices()
    overview = []
    for c in COMMODITIES:
        entry = {'commodity': c, **latest_prices.get(c, {})}
        try:
            pred = predict(c, HORIZONS[0], 'optimized')
            entry['next_price'] = pred['predictions'][-1]['price']
            entry['next_horizon'] = HORIZONS[0]
        except (FileNotFoundError, ValueError) as e:
            entry['next_price'] = None
            entry['error'] = str(e)
        overview.append(entry)
    return {'commodities': overview}

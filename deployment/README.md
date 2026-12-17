# Deployment Flask - Prediksi Harga Komoditas (TCN)

> **v3**: desain diganti ke gaya Material Design (Tailwind CDN + Material Symbols),
> mengikuti mockup yang diberikan user, tetap disambungkan ke backend Flask asli
> (`/api/overview`, `/api/predict/full`, `/api/history`) — bukan data dummy.
> Perubahan penting: mode **"Bandingkan" jadi default saat komoditas dipilih**,
> sehingga 3 garis (Aktual, Optimized, Baseline) langsung tampil bersamaan sejak
> render pertama chart, tidak menyusul satu-satu di render berikutnya. Chart.js
> tetap dimuat dari file lokal `static/chart.min.js` (bukan CDN) supaya jalan
> tanpa internet. Tailwind CSS-nya sendiri masih dari CDN (`cdn.tailwindcss.com`)
> karena tanpa proses build, jadi kalau device benar-benar offline saat
> membuka halaman pertama kali, tampilan akan hilang stylingnya (functionality
> tetap jalan). Kalau butuh 100% offline termasuk Tailwind, kasih tahu — perlu
> di-generate CSS statis lewat build step terpisah.

## 1. Struktur folder yang HARUS lengkap sebelum menjalankan

```
deployment/
├── app.py
├── inference.py
├── tcn_model.py
├── requirements.txt
├── models/                     <-- salin dari hasil export notebook (4.13)
│   ├── tcn_baseline_h7_beras.pth
│   ├── tcn_optimized_h7_beras.pth
│   └── ... (60 file: 3 horizon x 10 komoditas x 2 tipe model)
├── scalers/                    <-- salin dari hasil export notebook (4.13)
│   ├── scalers_h7.pkl
│   ├── scalers_h15.pkl
│   └── scalers_h30.pkl
├── config/                     <-- salin dari hasil export notebook (4.13)
│   ├── model_config.json
│   └── best_hyperparams.json
├── data/
│   └── harga_10komoditas_2017-2025-1.csv   <-- WAJIB disalin manual, belum ada
└── templates/
    └── index.html               <-- CSS & JS sudah inline di file ini (1 file saja)
```

Kalau folder `models/`, `scalers/`, `config/` dari notebook kamu sudah ada di
`tcn_project_2/deployment/`, tinggal **timpa/gabungkan** dengan folder hasil
scaffold ini (jangan sampai isi `models/`, `scalers/`, `config/` malah ke-replace
jadi kosong).

> **Dashboard sekarang punya 3 mode model**: `Optimized` (hasil tuning Optuna),
> `Baseline` (arsitektur default tanpa tuning), dan `Bandingkan` (menampilkan
> keduanya sekaligus dalam satu chart). Karena itu folder `models/` perlu berisi
> **60 file** `.pth` (bukan 30) — pastikan penamaan filenya konsisten:
> `tcn_optimized_h{horizon}_{komoditas_lowercase_underscore}.pth` dan
> `tcn_baseline_h{horizon}_{komoditas_lowercase_underscore}.pth`.
> Arsitektur baseline diasumsikan `num_filters=64, kernel_size=3, num_layers=3,
> dropout=0.2` (sesuai `TCN_DEFAULT` di notebook BAB 4.5.2) — kalau nilai
> default kamu berbeda, sesuaikan `TCN_BASELINE_PARAMS` di `inference.py`.

## 2. Setup virtual environment

```bash
cd deployment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

pip install -r requirements.txt
```

> PENTING: samakan versi `torch` dengan yang dipakai saat training di notebook
> (cek dengan `import torch; print(torch.__version__)` di notebook). Kalau beda
> versi major, `load_state_dict()` bisa saja tetap jalan, tapi lebih aman kalau
> sama persis untuk menghindari incompatibility yang jarang tapi bisa terjadi.

## 3. Salin dataset historis

Salin file `harga_10komoditas_2017-2025-1.csv` (yang dipakai untuk training)
ke dalam `deployment/data/`. File ini dipakai untuk menghitung ulang fitur
(lag, MA, EMA, dst.) dari data 60 hari terakhir setiap kali ada request prediksi.

> Kalau harga terbaru berubah setiap hari, jadwalkan proses yang meng-update
> CSV ini secara berkala (mis. cron job scraping harga), lalu panggil
> `inference.refresh_data_cache()` (lihat `inference.py`) supaya server tidak
> perlu di-restart untuk membaca data baru.

## 4. Jalankan server

```bash
flask --app app run --debug
# atau
python app.py
```

Buka browser ke `http://127.0.0.1:5000`.

## 5. Endpoint API yang tersedia

| Method | Endpoint            | Body/Query                          | Keterangan                                  |
|--------|----------------------|--------------------------------------|----------------------------------------------|
| GET    | `/api/commodities`   | -                                    | Daftar 10 komoditas                          |
| GET    | `/api/overview`      | -                                    | Ringkasan harga terakhir + prediksi H+7 Optimized untuk grid bento overview |
| GET    | `/api/history`       | `?commodity=Beras&days=90`           | Histori harga aktual N hari terakhir         |
| GET    | `/api/predict/full`  | `?commodity=Beras`                   | **Endpoint utama dashboard** — histori + SEMUA horizon x SEMUA model sekaligus |
| POST   | `/api/predict`       | `{"commodity": "Beras", "horizon": 7, "model_type": "optimized"}` | Prediksi 1 kombinasi saja (dipakai untuk integrasi lain / API eksternal) |

Contoh `curl`:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d "{\"commodity\": \"Beras\", \"horizon\": 7}"
```

## 6. Troubleshooting umum

- **`FileNotFoundError: Model tidak ditemukan`** → pastikan nama file `.pth` di
  `models/` sesuai pola `tcn_optimized_h{horizon}_{komoditas_lowercase_underscore}.pth`.
- **`FileNotFoundError: Dataset historis tidak ditemukan`** → CSV belum disalin ke `data/`.
- **Hasil prediksi terasa aneh/melenceng jauh** → cek apakah `FEATURE_COLS` &
  urutan kolom pada `model_config.json` cocok dengan yang dipakai saat training;
  urutan kolom SANGAT menentukan hasil model TCN.
- **Server lambat di request pertama** → jalankan `inference.preload_all_models()`
  (sudah otomatis dipanggil saat `app.py` start) supaya semua 30 model sudah
  di-load ke memori sejak awal, bukan lazy-load saat ada request.

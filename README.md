# ☕ Penerapan Algoritma Temporal Fusion Transformer untuk Klustering dan Prediksi Tren Ekspor Kopi Indonesia

## Deskripsi

Proyek ini mengimplementasikan pipeline end-to-end sesuai laporan penelitian **Alfian Nurfadillah (2026)**:

1. **Adaptasi & Preprocessing** dataset ekspor kopi Indonesia (2014–2024, **15.048 baris**, **57 negara tujuan**): hapus duplikat, interpolasi linier, feature engineering bebas *leakage*, split temporal **70% / 15% / 15%**, dan normalisasi **Min-Max Scaling [0, 1]**.
2. **Klustering** negara tujuan ekspor berdasarkan pola tren menggunakan **DTW + K-Means** → **2 kluster optimal**:
   - **Kluster 1 (Pasar Utama)**: 38 negara (didominasi Amerika Serikat, Italia, Jerman, Jepang)
   - **Kluster 2 (Pasar Berkembang)**: 19 negara (mencakup Malaysia, Mesir, India)
3. **Prediksi** nilai ekspor FOB (USD) menggunakan **Temporal Fusion Transformer (TFT)** (50 epoch, *Variable Selection Network*, *Quantile Loss*, interval ketidakpastian P10–P90, serta proyeksi 6 bulan ke depan Jan–Jun 2025).
4. **Perbandingan Apple-to-Apple** TFT vs baseline (**SARIMA** & **LSTM**) pada **test set yang sama (Mei–Okt 2023)** menggunakan 3 metrik evaluasi laporan: **MAE**, **RMSE**, dan **R²**.
5. **Visualisasi Interaktif** melalui **Streamlit Dashboard** (`app.py`).

## Instalasi & Menjalankan (Rekomendasi: Python 3.11 + `uv`)

```bash
# 1. Buat virtual environment Python 3.11 & install dependencies
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Jalankan pipeline lengkap (adaptasi data → preprocessing → EDA → clustering → TFT → baselines → evaluasi)
.venv/bin/python run_pipeline.py

#    Atau mode cepat (tanpa training TFT & baselines):
.venv/bin/python run_pipeline.py --quick

# 3. Buka dashboard interaktif
.venv/bin/streamlit run app.py
```

## Struktur Proyek

```
tft-ekspor-kopi/
├── config.py                  # Konfigurasi global (split, hyperparameter TFT 50 epoch, path)
├── run_pipeline.py            # Pipeline runner end-to-end
├── app.py                     # Streamlit dashboard interaktif (5 tab)
├── requirements.txt           # Dependencies (kompatibel Python 3.11)
├── src/
│   ├── data_adapter.py        # Adaptasi data riil tahunan → bulanan (ton, USD FOB, USD/kg)
│   ├── data_generator.py      # Fallback generator sintetis (jika CSV riil tidak ada)
│   ├── preprocessing.py       # Cleaning, interpolasi linier, feature engineering, Min-Max Scaling
│   ├── clustering.py          # DTW + K-Means (Pasar Utama & Pasar Berkembang)
│   ├── tft_model.py           # TFT (50 epoch), VSN importance, loss history, future forecast
│   ├── baseline_models.py     # SARIMA & LSTM (apple-to-apple, zero leakage)
│   ├── evaluation.py          # Metrik evaluasi: MAE, RMSE, R²
│   └── visualization.py       # Plotting utilities EDA (satuan ton & USD)
├── data/
│   ├── raw/                   # Dataset Ekspor Kopi.csv & ekspor_kopi_indonesia.csv
│   └── processed/             # ekspor_kopi_processed.csv & ekspor_kopi_normalized.csv
├── models/                    # clustering_model.pkl, minmax_scaler.pkl, tft_best.ckpt, lstm_best.pt
└── results/                   # Hasil evaluasi, prediksi TFT/baseline, VSN, loss history & plots/
```

## Dataset

Bersumber dari data historis **BPS**, **Observatory of Economic Complexity (OEC)**, dan **Kementerian Perdagangan (Kemendag)**:
- **Periode**: Januari 2014 – Desember 2024 (bulanan, 132 bulan)
- **Negara tujuan**: 57 negara (minimal 8 tahun ekspor aktif)
- **Jenis kopi**: Robusta & Arabica (114 deret waktu)
- **Total data**: 15.048 baris
- **Satuan**: Volume ekspor dalam **ton** (`volume_ton`), nilai FOB dalam **USD** (`value_usd`), harga dalam **USD/kg** (`price_per_kg`)
- **Variabel utama**: `volume_ton`, `value_usd`, `price_per_kg`, `global_coffee_price`, `usd_idr_rate`, `production`, fitur lag (`volume_lag_1`, `volume_lag_12`), rolling (`volume_rolling_3m/6m/12m`), `yoy_growth`, `mom_growth`, `price_ratio`, `volume_share`, `seasonal_strength`.

## Evaluasi

Sesuai laporan penelitian, evaluasi model menggunakan **3 metrik utama**:
- **MAE** (*Mean Absolute Error*)
- **RMSE** (*Root Mean Squared Error*)
- **R²** (*Coefficient of Determination*)

## Tech Stack

| Komponen | Library |
|----------|---------|
| Data & Scaling | pandas, numpy, scikit-learn |
| Visualization | matplotlib, seaborn, plotly |
| Clustering | tslearn (DTW + K-Means) |
| TFT | pytorch-forecasting, lightning, PyTorch |
| Baseline | statsmodels (SARIMA), PyTorch (LSTM) |
| Dashboard | Streamlit |

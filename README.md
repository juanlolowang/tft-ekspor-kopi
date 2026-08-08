# ☕ Penerapan Algoritma Temporal Fusion Transformer untuk Klustering dan Prediksi Tren Ekspor Kopi Indonesia

## Deskripsi

Proyek ini mengimplementasikan pipeline end-to-end untuk:

1. **Klustering** negara tujuan ekspor kopi berdasarkan pola tren menggunakan **DTW + K-Means**
2. **Prediksi** tren ekspor kopi Indonesia menggunakan **Temporal Fusion Transformer (TFT)**
3. **Perbandingan** performa TFT vs baseline models (**SARIMA** & **LSTM**)
4. **Visualisasi** interaktif melalui **Streamlit Dashboard**

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Jalankan pipeline (quick mode — tanpa TFT & baselines)
python run_pipeline.py --quick

# 3. Jalankan pipeline lengkap (dengan training model)
python run_pipeline.py

# 4. Buka dashboard
streamlit run app.py
```

## Struktur Proyek

```
tft-ekspor-kopi/
├── config.py                  # Konfigurasi global
├── run_pipeline.py            # Pipeline runner
├── app.py                     # Streamlit dashboard
├── requirements.txt           # Dependencies
├── src/
│   ├── data_generator.py      # Generate dataset sintetis
│   ├── preprocessing.py       # Feature engineering & split
│   ├── clustering.py          # DTW + K-Means
│   ├── tft_model.py           # Temporal Fusion Transformer
│   ├── baseline_models.py     # SARIMA & LSTM
│   ├── evaluation.py          # Metrik evaluasi
│   └── visualization.py       # Plotting utilities
├── data/
│   ├── raw/                   # Data mentah
│   └── processed/             # Data setelah preprocessing
├── models/                    # Model checkpoints
└── results/                   # Hasil evaluasi & plots
```

## Dataset

Dataset sintetis yang realistis berdasarkan pola historis BPS/UN Comtrade:
- **Periode**: Januari 2010 – Desember 2025 (bulanan)
- **Negara tujuan**: 20 negara (USA, Japan, Germany, dll)
- **Jenis kopi**: Robusta & Arabica
- **Fitur**: volume, nilai, harga, kurs, harga kopi global, dll

## Metode

### Clustering
- **Algoritma**: K-Means dengan Dynamic Time Warping (DTW)
- **Library**: tslearn
- **Evaluasi**: Silhouette Score, Elbow Method

### Prediksi
- **Model utama**: Temporal Fusion Transformer (TFT)
- **Library**: pytorch-forecasting, pytorch-lightning
- **Baseline**: SARIMA (statsmodels), LSTM (PyTorch)

### Evaluasi
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)
- R² (Coefficient of Determination)

## Tech Stack

| Komponen | Library |
|----------|---------|
| Data | pandas, numpy |
| Visualization | matplotlib, seaborn, plotly |
| Clustering | tslearn |
| TFT | pytorch-forecasting |
| ARIMA | statsmodels |
| LSTM | PyTorch |
| Dashboard | Streamlit |

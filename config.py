"""
Konfigurasi Global — TFT Ekspor Kopi Indonesia
================================================
Semua parameter proyek terpusat di sini.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────
# Direktori
# ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Buat direktori kalau belum ada
for d in [RAW_DIR, PROCESSED_DIR, MODEL_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# Data Generation
# ─────────────────────────────────────────────
START_DATE = "2014-01-01"
END_DATE = "2024-12-31"

# Negara tujuan ekspor — diupdate otomatis oleh data_adapter dari data real
# Hanya negara dengan >= MIN_ACTIVE_YEARS tahun ekspor non-zero
MIN_ACTIVE_YEARS = 8

COUNTRIES = [
    "United States", "Japan", "Germany", "Italy", "Malaysia",
    "Egypt", "United Kingdom", "Belgium", "India", "Philippines",
    "South Korea", "Morocco", "Australia", "Russia", "Spain",
    "Algeria", "Netherlands", "Thailand", "Singapore", "Canada"
]

COFFEE_TYPES = ["Robusta", "Arabica"]

# Rasio Robusta vs Arabica (Indonesia ~75% Robusta)
ROBUSTA_RATIO = 0.75

RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

ROLLING_WINDOWS = [3, 6, 12]
LAG_PERIODS = [1, 3, 6, 12]

# ─────────────────────────────────────────────
# Clustering (DTW + K-Means)
# ─────────────────────────────────────────────
CLUSTER_K_RANGE = range(2, 8)  # Cari optimal K dari 2 sampai 7
DTW_METRIC = "dtw"
CLUSTERING_RANDOM_STATE = 42
CLUSTER_LABELS = {
    0: "Pasar Utama",
    1: "Pasar Berkembang",
}

# ─────────────────────────────────────────────
# TFT Model
# ─────────────────────────────────────────────
TFT_MAX_ENCODER_LENGTH = 24       # 24 bulan lookback
TFT_MAX_PREDICTION_LENGTH = 6    # 6 bulan forecast horizon
TFT_HIDDEN_SIZE = 32
TFT_HIDDEN_CONTINUOUS_SIZE = 16
TFT_ATTENTION_HEAD_SIZE = 4
TFT_DROPOUT = 0.15
TFT_LEARNING_RATE = 0.003
TFT_BATCH_SIZE = 64
TFT_MAX_EPOCHS = 50              # Sesuai Laporan Bab IV (50 epoch)
TFT_EARLY_STOP_PATIENCE = 12
TFT_GRADIENT_CLIP = 0.1

# ─────────────────────────────────────────────
# LSTM Baseline
# ─────────────────────────────────────────────
LSTM_HIDDEN_SIZE = 64
LSTM_NUM_LAYERS = 2
LSTM_DROPOUT = 0.2
LSTM_LEARNING_RATE = 0.001
LSTM_EPOCHS = 50
LSTM_BATCH_SIZE = 32

# ─────────────────────────────────────────────
# File Paths
# ─────────────────────────────────────────────
RAW_DATA_FILE = RAW_DIR / "ekspor_kopi_indonesia.csv"
PROCESSED_DATA_FILE = PROCESSED_DIR / "ekspor_kopi_processed.csv"
NORMALIZED_DATA_FILE = PROCESSED_DIR / "ekspor_kopi_normalized.csv"
MINMAX_SCALER_PATH = MODEL_DIR / "minmax_scaler.pkl"
CLUSTERING_RESULTS_FILE = RESULTS_DIR / "clustering_results.csv"
EVALUATION_RESULTS_FILE = RESULTS_DIR / "evaluation_results.csv"
TFT_PREDICTIONS_FILE = RESULTS_DIR / "tft_predictions.csv"
TFT_FUTURE_FORECAST_FILE = RESULTS_DIR / "tft_future_forecast.csv"
TFT_IMPORTANCE_FILE = RESULTS_DIR / "tft_variable_importance.csv"
TFT_LOSS_HISTORY_FILE = RESULTS_DIR / "tft_loss_history.csv"
TFT_MODEL_PATH = MODEL_DIR / "tft_best.ckpt"
LSTM_MODEL_PATH = MODEL_DIR / "lstm_best.pt"

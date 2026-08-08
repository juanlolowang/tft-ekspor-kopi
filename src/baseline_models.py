"""
Baseline Models — ARIMA & LSTM untuk Perbandingan dengan TFT
=============================================================
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ═══════════════════════════════════════════
# ARIMA / SARIMA
# ═══════════════════════════════════════════

def run_sarima_forecast(train_series, test_length, order=(1,1,1), seasonal_order=(1,1,1,12)):
    """Fit SARIMA dan forecast test_length steps."""
    try:
        model = SARIMAX(train_series, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        fitted = model.fit(disp=False, maxiter=200)
        forecast = fitted.forecast(steps=test_length)
        return forecast.values
    except Exception as e:
        # Fallback ke naive forecast
        return np.full(test_length, train_series.iloc[-1])


def run_arima_pipeline(df, forecast_horizon=6):
    """Jalankan ARIMA untuk semua group dan return prediksi."""
    print("=" * 60 + "\n📉 ARIMA/SARIMA PIPELINE\n" + "=" * 60)

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]

    results = []
    groups = df["group_id"].unique()

    for group in tqdm(groups, desc="SARIMA Forecasting"):
        g_train = train_df[train_df["group_id"] == group].sort_values("time_idx")
        g_test = test_df[test_df["group_id"] == group].sort_values("time_idx")

        if len(g_test) == 0 or len(g_train) < 24:
            continue

        train_series = g_train["value_usd"]
        test_actual = g_test["value_usd"].values[:forecast_horizon]
        n_pred = len(test_actual)

        forecast = run_sarima_forecast(train_series, n_pred)

        for i in range(n_pred):
            results.append({
                "group_id": group,
                "horizon": i + 1,
                "actual": test_actual[i],
                "predicted": forecast[i],
                "model": "SARIMA"
            })

    results_df = pd.DataFrame(results)
    print(f"✅ SARIMA selesai: {len(results_df)} predictions")
    return results_df


# ═══════════════════════════════════════════
# LSTM
# ═══════════════════════════════════════════

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=6, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out


def create_lstm_sequences(series, lookback=24, horizon=6):
    """Buat sequences dari time series untuk LSTM."""
    X, y = [], []
    for i in range(len(series) - lookback - horizon + 1):
        X.append(series[i:i+lookback])
        y.append(series[i+lookback:i+lookback+horizon])
    return np.array(X), np.array(y)


def train_lstm_model(X_train, y_train, X_val, y_val):
    """Train LSTM model."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = torch.FloatTensor(X_train).unsqueeze(-1).to(device)
    y_tr = torch.FloatTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).unsqueeze(-1).to(device)
    y_v = torch.FloatTensor(y_val).to(device)

    train_ds = TensorDataset(X_tr, y_tr)
    train_dl = DataLoader(train_ds, batch_size=config.LSTM_BATCH_SIZE, shuffle=True)

    model = LSTMModel(
        hidden_size=config.LSTM_HIDDEN_SIZE,
        num_layers=config.LSTM_NUM_LAYERS,
        output_size=y_train.shape[1],
        dropout=config.LSTM_DROPOUT
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LSTM_LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(config.LSTM_EPOCHS):
        model.train()
        train_loss = 0
        for xb, yb in train_dl:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_pred = model(X_v)
            val_loss = criterion(val_pred, y_v).item()

        scheduler.step(val_loss)
        train_loss /= len(train_dl)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), config.LSTM_MODEL_PATH)
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 10:
            print(f"   Early stopping at epoch {epoch+1}")
            break

        if (epoch + 1) % 10 == 0:
            print(f"   Epoch {epoch+1}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

    model.load_state_dict(torch.load(config.LSTM_MODEL_PATH, weights_only=True))
    return model


def run_lstm_pipeline(df, lookback=24, horizon=6):
    """Jalankan LSTM untuk semua group."""
    print("=" * 60 + "\n🔮 LSTM PIPELINE\n" + "=" * 60)

    results = []
    groups = df["group_id"].unique()

    # Aggregate per group
    for group in tqdm(groups, desc="LSTM Forecasting"):
        g_data = df[df["group_id"] == group].sort_values("time_idx")

        if len(g_data) < lookback + horizon + 10:
            continue

        values = g_data["value_usd"].values
        # Normalize (Menggunakan Min-Max Scaling sesuai Laporan Bab 2)
        min_val, max_val = values.min(), values.max() + 1e-8
        values_norm = (values - min_val) / (max_val - min_val)

        X, y = create_lstm_sequences(values_norm, lookback, horizon)
        if len(X) < 5:
            continue

        # Split
        split_idx = int(len(X) * 0.8)
        X_train, y_train = X[:split_idx], y[:split_idx]
        X_val, y_val = X[split_idx:], y[split_idx:]

        model = train_lstm_model(X_train, y_train, X_val, y_val)

        # Predict last sequence
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            x_last = torch.FloatTensor(X_val[-1:]).unsqueeze(-1).to(device)
            pred = model(x_last).cpu().numpy()[0]

        # Denormalize (Min-Max)
        pred_denorm = pred * (max_val - min_val) + min_val
        actual_denorm = y_val[-1] * (max_val - min_val) + min_val

        for i in range(horizon):
            results.append({
                "group_id": group,
                "horizon": i + 1,
                "actual": actual_denorm[i],
                "predicted": pred_denorm[i],
                "model": "LSTM"
            })

    results_df = pd.DataFrame(results)
    print(f"✅ LSTM selesai: {len(results_df)} predictions")
    return results_df


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    arima_results = run_arima_pipeline(df)
    lstm_results = run_lstm_pipeline(df)
    all_results = pd.concat([arima_results, lstm_results], ignore_index=True)
    all_results.to_csv(config.RESULTS_DIR / "baseline_results.csv", index=False)
    print(f"\n✅ All baseline results saved")

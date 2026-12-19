"""
Baseline Models — SARIMA & LSTM untuk Perbandingan Apple-to-Apple dengan TFT
===============================================================================
Ketiga model (TFT, SARIMA, LSTM) dievaluasi pada window TEST SET yang PERSIS SAMA:
- History maksimal untuk encoder/fit: akhir split val (2023-04)
- Target evaluasi: 6 bulan pertama unseen test set (2023-05 s.d. 2023-10)
- Zero data leakage: normalisasi Min-Max LSTM hanya di-fit pada split train.
"""

import copy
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


# ═══════════════════════════════════════════
# SARIMA
# ═══════════════════════════════════════════

def run_sarima_forecast(train_series: pd.Series, test_length: int,
                        order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)) -> np.ndarray:
    """Fit SARIMA pada histori hingga akhir val dan forecast test_length langkah."""
    try:
        model = SARIMAX(
            train_series.values,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        fitted = model.fit(disp=False, maxiter=200)
        forecast = np.asarray(fitted.forecast(steps=test_length), dtype=float)
        if not np.all(np.isfinite(forecast)):
            raise ValueError("Non-finite forecast")
        return np.clip(forecast, 0.0, None)
    except Exception:
        # Fallback naive forecast menggunakan nilai terakhir yang diketahui
        return np.full(test_length, max(float(train_series.iloc[-1]), 0.0))


def run_arima_pipeline(df: pd.DataFrame, forecast_horizon: int = 6) -> pd.DataFrame:
    """
    Jalankan SARIMA untuk seluruh group:
    - Fit pada data train + val (<= 2023-04) agar tidak ada celah 20 bulan
    - Prediksi tepat 6 bulan pertama test set (2023-05 s.d. 2023-10)
    """
    print("=" * 60 + "\n📉 ARIMA/SARIMA PIPELINE (Apple-to-Apple Test Set)\n" + "=" * 60)

    hist_df = df[df["split"].isin(["train", "val"])]
    test_df = df[df["split"] == "test"]

    results = []
    groups = sorted(df["group_id"].unique())

    for group in tqdm(groups, desc="SARIMA Forecasting"):
        g_hist = hist_df[hist_df["group_id"] == group].sort_values("time_idx")
        g_test = test_df[test_df["group_id"] == group].sort_values("time_idx").head(forecast_horizon)

        if len(g_test) == 0 or len(g_hist) < 24:
            continue

        forecast = run_sarima_forecast(g_hist["value_usd"], len(g_test))

        for i, (_, row) in enumerate(g_test.iterrows()):
            results.append({
                "group_id": group,
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "horizon": i + 1,
                "actual": round(float(row["value_usd"]), 2),
                "predicted": round(float(forecast[i]), 2),
                "model": "SARIMA",
            })

    results_df = pd.DataFrame(results).sort_values(["group_id", "horizon"]).reset_index(drop=True)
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
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def create_lstm_sequences_by_split(values_norm: np.ndarray, time_idxs: np.ndarray,
                                   train_max_idx: int, val_max_idx: int,
                                   lookback: int = 24, horizon: int = 6):
    """
    Buat sequence LSTM dengan pembagian temporal ketat tanpa data leakage:
    - Train sequence: seluruh target berada di <= train_max_idx
    - Val sequence: seluruh target berada di (train_max_idx+1 .. val_max_idx)
    """
    X_train, y_train = [], []
    X_val, y_val = [], []

    for i in range(len(values_norm) - lookback - horizon + 1):
        target_end_idx = time_idxs[i + lookback + horizon - 1]
        target_start_idx = time_idxs[i + lookback]
        if target_end_idx <= train_max_idx:
            X_train.append(values_norm[i:i + lookback])
            y_train.append(values_norm[i + lookback:i + lookback + horizon])
        elif target_start_idx > train_max_idx and target_end_idx <= val_max_idx:
            X_val.append(values_norm[i:i + lookback])
            y_val.append(values_norm[i + lookback:i + lookback + horizon])

    return (
        np.array(X_train, dtype=np.float32),
        np.array(y_train, dtype=np.float32),
        np.array(X_val, dtype=np.float32),
        np.array(y_val, dtype=np.float32),
    )


def train_lstm_model(X_train, y_train, X_val, y_val):
    """Train LSTM dengan early stopping & checkpoint terbaik di memori."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr = torch.FloatTensor(X_train).unsqueeze(-1).to(device)
    y_tr = torch.FloatTensor(y_train).to(device)
    X_v = torch.FloatTensor(X_val).unsqueeze(-1).to(device)
    y_v = torch.FloatTensor(y_val).to(device)

    train_dl = DataLoader(
        TensorDataset(X_tr, y_tr),
        batch_size=config.LSTM_BATCH_SIZE,
        shuffle=True,
    )

    model = LSTMModel(
        hidden_size=config.LSTM_HIDDEN_SIZE,
        num_layers=config.LSTM_NUM_LAYERS,
        output_size=y_train.shape[1],
        dropout=config.LSTM_DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LSTM_LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for _ in range(config.LSTM_EPOCHS):
        model.train()
        for xb, yb in train_dl:
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_v), y_v).item()

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= 10:
            break

    model.load_state_dict(best_state)
    return model, best_state, best_val_loss


def run_lstm_pipeline(df: pd.DataFrame, lookback: int = 24, horizon: int = 6) -> pd.DataFrame:
    """
    Jalankan LSTM untuk seluruh group tanpa data leakage:
    - Min-Max scaling di-fit HANYA pada split train
    - Train pada split train, validasi/early-stopping pada split val
    - Prediksi tepat 6 bulan pertama unseen test set (2023-05 s.d. 2023-10)
    """
    print("=" * 60 + "\n🔮 LSTM PIPELINE (Zero Leakage, Apple-to-Apple Test Set)\n" + "=" * 60)

    np.random.seed(config.RANDOM_SEED)
    torch.manual_seed(config.RANDOM_SEED)

    train_max_idx = int(df[df["split"] == "train"]["time_idx"].max())
    val_max_idx = int(df[df["split"] == "val"]["time_idx"].max())

    results = []
    groups = sorted(df["group_id"].unique())
    saved_sample_state = None
    best_global_val = float("inf")

    for group in tqdm(groups, desc="LSTM Forecasting"):
        g_data = df[df["group_id"] == group].sort_values("time_idx")
        g_hist = g_data[g_data["time_idx"] <= val_max_idx]
        g_test = g_data[g_data["time_idx"] > val_max_idx].head(horizon)

        if len(g_test) == 0 or len(g_hist) < lookback + horizon + 5:
            continue

        # Fit Min-Max HANYA pada split train!
        train_vals = g_data[g_data["time_idx"] <= train_max_idx]["value_usd"].values.astype(float)
        min_val = float(train_vals.min())
        max_val = float(train_vals.max())
        denom = (max_val - min_val) if (max_val - min_val) > 1e-8 else 1.0

        hist_vals = g_hist["value_usd"].values.astype(float)
        hist_norm = (hist_vals - min_val) / denom
        hist_tidx = g_hist["time_idx"].values.astype(int)

        X_train, y_train, X_val, y_val = create_lstm_sequences_by_split(
            hist_norm, hist_tidx, train_max_idx, val_max_idx, lookback=lookback, horizon=horizon
        )

        if len(X_train) < 5 or len(X_val) < 1 or (max_val - min_val) <= 1e-8:
            # Fallback jika series konstan
            pred_denorm = np.full(len(g_test), max(float(hist_vals[-1]), 0.0))
        else:
            model, best_state, best_val = train_lstm_model(X_train, y_train, X_val, y_val)
            if best_val < best_global_val:
                best_global_val = best_val
                saved_sample_state = best_state

            device = next(model.parameters()).device
            model.eval()
            with torch.no_grad():
                x_test = torch.FloatTensor(hist_norm[-lookback:]).unsqueeze(0).unsqueeze(-1).to(device)
                pred_norm = model(x_test).cpu().numpy()[0][:len(g_test)]
            pred_denorm = np.clip(pred_norm * denom + min_val, 0.0, None)

        for i, (_, row) in enumerate(g_test.iterrows()):
            results.append({
                "group_id": group,
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "horizon": i + 1,
                "actual": round(float(row["value_usd"]), 2),
                "predicted": round(float(pred_denorm[i]), 2),
                "model": "LSTM",
            })

    if saved_sample_state is not None:
        torch.save(saved_sample_state, config.LSTM_MODEL_PATH)

    results_df = pd.DataFrame(results).sort_values(["group_id", "horizon"]).reset_index(drop=True)
    print(f"✅ LSTM selesai: {len(results_df)} predictions")
    return results_df


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    arima_results = run_arima_pipeline(df)
    lstm_results = run_lstm_pipeline(df)
    all_results = pd.concat([arima_results, lstm_results], ignore_index=True)
    all_results.to_csv(config.RESULTS_DIR / "baseline_results.csv", index=False)
    print(f"\n✅ All baseline results saved")

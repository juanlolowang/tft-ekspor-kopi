"""
TFT Model — Temporal Fusion Transformer untuk Prediksi Ekspor Kopi
====================================================================
Sesuai Laporan Penelitian Bab IV:
- Pelatihan 50 epoch dengan EarlyStopping & checkpoint terbaik
- Fitur multivariat termasuk static covariates (country, coffee_type, cluster_id)
  serta seluruh fitur VSN (volume_lag_1, global_coffee_price, volume_rolling_12m,
  volume_lag_12, usd_idr_rate, price_ratio, seasonal_strength, production, dll.)
- Evaluasi resmi pada UNSEEN TEST SET (2023-05 s.d. 2023-10, apple-to-apple vs SARIMA & LSTM)
- Ekstraksi otomatis Variable Importance (VSN) dan kurva Training vs Validation Loss
- Proyeksi masa depan 6 bulan (2025-01 s.d. 2025-06) untuk dashboard interaktif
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
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import MinMaxScaler
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Fitur internal pytorch-forecasting yang disaring dari grafik VSN agar fokus pada fitur domain
_INTERNAL_VSN_VARS = {
    "relative_time_idx",
    "encoder_length",
    "value_usd_center",
    "value_usd_scale",
    "time_idx",
}


class LossHistoryCallback(Callback):
    """Simpan riwayat training_loss dan val_loss setiap epoch."""

    def __init__(self):
        super().__init__()
        self.history = []

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        metrics = trainer.callback_metrics
        val_loss = metrics.get("val_loss")
        train_loss = metrics.get("train_loss_epoch")
        if train_loss is None:
            train_loss = metrics.get("train_loss")

        row = {
            "epoch": int(trainer.current_epoch + 1),
            "train_loss": float(train_loss.detach().cpu().item()) if train_loss is not None else np.nan,
            "val_loss": float(val_loss.detach().cpu().item()) if val_loss is not None else np.nan,
        }
        self.history.append(row)


def prepare_tft_data(df: pd.DataFrame, cluster_map=None) -> pd.DataFrame:
    df = df.copy()
    if cluster_map:
        df["cluster_id"] = df["country"].map(cluster_map).fillna(0).astype(int).astype(str)
    else:
        df["cluster_id"] = "0"
    df["time_idx"] = df["time_idx"].astype(int)
    df["value_usd"] = df["value_usd"].astype(float)
    for col in ["country", "coffee_type", "cluster_id", "group_id"]:
        df[col] = df[col].astype(str)
    df = df.sort_values(["group_id", "time_idx"]).reset_index(drop=True)
    return df


def create_datasets(df: pd.DataFrame):
    """
    Buat train, val, dan test TimeSeriesDataSet tanpa data leakage:
    - train: seluruh jendela di split train (2014-01 s.d. 2021-08)
    - val: seluruh rolling window di split val (2021-09 s.d. 2023-04)
    - test: tepat 6 bulan pertama unseen test set (2023-05 s.d. 2023-10),
            menggunakan riwayat encoder hanya <= 2023-04.
    """
    max_encoder = config.TFT_MAX_ENCODER_LENGTH
    max_prediction = config.TFT_MAX_PREDICTION_LENGTH

    train_max_idx = int(df[df["split"] == "train"]["time_idx"].max())
    val_max_idx = int(df[df["split"] == "val"]["time_idx"].max())
    test_eval_end_idx = val_max_idx + max_prediction

    train_df = df[df["time_idx"] <= train_max_idx].copy()
    val_df = df[df["time_idx"] <= val_max_idx].copy()
    test_df = df[df["time_idx"] <= test_eval_end_idx].copy()

    known_reals = [
        "time_idx", "month", "quarter",
        "global_coffee_price", "usd_idr_rate", "production", "seasonal_strength",
    ]
    unknown_reals = [
        "value_usd", "volume_ton", "price_per_kg",
        "volume_lag_1", "volume_lag_12",
        "volume_rolling_3m", "volume_rolling_6m", "volume_rolling_12m",
        "yoy_growth", "mom_growth", "volume_log", "price_ratio", "volume_share",
    ]

    # Gunakan MinMaxScaler untuk semua kovariat kontinu sesuai laporan (JANGAN sertakan target/time_idx)
    cov_to_scale = [c for c in (known_reals + unknown_reals) if c not in {"time_idx", "value_usd"}]
    scalers = {c: MinMaxScaler(feature_range=(0, 1)) for c in cov_to_scale}

    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target="value_usd",
        group_ids=["group_id"],
        min_encoder_length=max_encoder // 2,
        max_encoder_length=max_encoder,
        min_prediction_length=1,
        max_prediction_length=max_prediction,
        static_categoricals=["country", "coffee_type", "cluster_id"],
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=unknown_reals,
        scalers=scalers,
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation="log1p"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    validation = TimeSeriesDataSet.from_dataset(
        training,
        val_df,
        min_prediction_idx=train_max_idx + 1,
        stop_randomization=True,
    )

    test_ds = TimeSeriesDataSet.from_dataset(
        training,
        test_df,
        predict=True,
        stop_randomization=True,
    )

    train_dl = training.to_dataloader(train=True, batch_size=config.TFT_BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)
    test_dl = test_ds.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)

    print(f"✅ Datasets created (zero leakage):")
    print(f"   Train windows: {len(training):,} (<= time_idx {train_max_idx})")
    print(f"   Val windows:   {len(validation):,} (time_idx {train_max_idx+1}..{val_max_idx})")
    print(f"   Test windows:  {len(test_ds):,} (predict time_idx {val_max_idx+1}..{test_eval_end_idx})")
    return training, validation, test_ds, train_dl, val_dl, test_dl


def build_tft_model(training_dataset: TimeSeriesDataSet) -> TemporalFusionTransformer:
    model = TemporalFusionTransformer.from_dataset(
        training_dataset,
        learning_rate=config.TFT_LEARNING_RATE,
        hidden_size=config.TFT_HIDDEN_SIZE,
        attention_head_size=config.TFT_ATTENTION_HEAD_SIZE,
        dropout=config.TFT_DROPOUT,
        hidden_continuous_size=config.TFT_HIDDEN_CONTINUOUS_SIZE,
        output_size=7,
        loss=QuantileLoss(),
        log_interval=0,
        reduce_on_plateau_patience=4,
    )
    print(f"🧠 TFT params: {sum(p.numel() for p in model.parameters()):,}")
    return model


def train_tft(model: TemporalFusionTransformer, train_dl, val_dl):
    # Pastikan nama checkpoint eksak sesuai config.TFT_MODEL_PATH
    if config.TFT_MODEL_PATH.exists():
        config.TFT_MODEL_PATH.unlink()

    early_stop = EarlyStopping(
        monitor="val_loss",
        min_delta=1e-4,
        patience=config.TFT_EARLY_STOP_PATIENCE,
        mode="min",
    )
    checkpoint = ModelCheckpoint(
        dirpath=str(config.MODEL_DIR),
        filename=config.TFT_MODEL_PATH.stem,
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        enable_version_counter=False,
    )
    loss_cb = LossHistoryCallback()

    trainer = pl.Trainer(
        max_epochs=config.TFT_MAX_EPOCHS,
        accelerator="cpu",
        devices=1,
        gradient_clip_val=config.TFT_GRADIENT_CLIP,
        callbacks=[early_stop, checkpoint, loss_cb],
        enable_progress_bar=False,
        log_every_n_steps=20,
        enable_model_summary=False,
    )
    print(f"\n🚀 Training TFT (max_epochs={config.TFT_MAX_EPOCHS}, CPU)...")
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    loss_df = pd.DataFrame(loss_cb.history)
    loss_df.to_csv(config.TFT_LOSS_HISTORY_FILE, index=False)
    print(f"✅ Best val_loss: {checkpoint.best_model_score:.4f} (stopped at epoch {len(loss_df)})")
    print(f"   Checkpoint saved: {checkpoint.best_model_path}")
    print(f"   Loss history saved: {config.TFT_LOSS_HISTORY_FILE}")
    return trainer, loss_df


def predict_tft_dataframe(model: TemporalFusionTransformer, dataloader, df_ref: pd.DataFrame):
    """
    Prediksi menggunakan mode='raw' untuk mendapatkan quantile (p10, p50, p90)
    dan interpretasi VSN, lalu sejajarkan secara eksak ke (group_id, date, actual).
    """
    raw = model.predict(dataloader, mode="raw", return_x=True, return_index=True)
    pred_tensor = raw.output.prediction.detach().cpu().numpy()  # (N, horizon, 7)
    index_df = raw.index.reset_index(drop=True)

    # Indeks kuantil standar pytorch-forecasting QuantileLoss: [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
    p10 = np.clip(pred_tensor[:, :, 1], 0.0, None)
    p50 = np.clip(pred_tensor[:, :, 3], 0.0, None)
    p90 = np.clip(pred_tensor[:, :, 5], 0.0, None)

    lookup = df_ref.set_index(["group_id", "time_idx"])[["country", "coffee_type", "date", "value_usd"]]

    records = []
    n_series, horizon = p50.shape
    for i in range(n_series):
        group_id = str(index_df.loc[i, "group_id"])
        start_idx = int(index_df.loc[i, "time_idx"])
        for h in range(horizon):
            t_idx = start_idx + h
            if (group_id, t_idx) not in lookup.index:
                continue
            row = lookup.loc[(group_id, t_idx)]
            records.append({
                "group_id": group_id,
                "country": row["country"],
                "coffee_type": row["coffee_type"],
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "horizon": h + 1,
                "actual": round(float(row["value_usd"]), 2),
                "predicted": round(float(p50[i, h]), 2),
                "p10": round(float(p10[i, h]), 2),
                "p90": round(float(p90[i, h]), 2),
            })

    preds_df = pd.DataFrame(records).sort_values(["group_id", "horizon"]).reset_index(drop=True)
    preds_df.to_csv(config.TFT_PREDICTIONS_FILE, index=False)
    print(f"✅ TFT test predictions saved: {config.TFT_PREDICTIONS_FILE} ({len(preds_df)} rows)")
    return preds_df, raw


def extract_variable_importance(model: TemporalFusionTransformer, raw_output) -> pd.DataFrame:
    """Ekstrak bobot aktual dari Variable Selection Network (VSN) TFT."""
    interpretation = model.interpret_output(raw_output, reduction="sum")
    enc_weights = interpretation["encoder_variables"].detach().cpu().numpy()
    enc_names = list(model.encoder_variables)

    items = []
    for name, w in zip(enc_names, enc_weights):
        if name in _INTERNAL_VSN_VARS:
            continue
        items.append({"feature": name, "raw_weight": float(w)})

    imp_df = pd.DataFrame(items).sort_values("raw_weight", ascending=False).reset_index(drop=True)
    total = imp_df["raw_weight"].sum()
    imp_df["importance"] = imp_df["raw_weight"] / total if total > 0 else 0.0
    imp_df = imp_df[["feature", "importance"]]
    imp_df.to_csv(config.TFT_IMPORTANCE_FILE, index=False)
    print(f"✅ VSN Variable Importance saved: {config.TFT_IMPORTANCE_FILE}")
    print(imp_df.head(8).to_string(index=False))
    return imp_df


def forecast_future_tft(
    model: TemporalFusionTransformer,
    training_ds: TimeSeriesDataSet,
    df: pd.DataFrame,
    horizon: int = None,
) -> pd.DataFrame:
    """Proyeksi masa depan (Jan–Jun 2025) berbasis model TFT terlatih."""
    if horizon is None:
        horizon = config.TFT_MAX_PREDICTION_LENGTH

    df_hist = df.copy()
    last_date = pd.Timestamp(df_hist["date"].max())
    last_time_idx = int(df_hist["time_idx"].max())

    # Ambil nilai musiman & nilai makro terakhir per grup
    season_lookup = (
        df_hist[df_hist["split"] == "train"]
        .groupby(["group_id", "month"])["seasonal_strength"]
        .first()
        .to_dict()
    )

    future_rows = []
    for group_id, g_df in df_hist.groupby("group_id"):
        last_row = g_df.sort_values("time_idx").iloc[-1].to_dict()
        for step in range(1, horizon + 1):
            f_date = last_date + pd.DateOffset(months=step)
            f_month = int(f_date.month)
            f_row = last_row.copy()
            f_row["date"] = f_date
            f_row["year"] = int(f_date.year)
            f_row["month"] = f_month
            f_row["quarter"] = (f_month - 1) // 3 + 1
            f_row["time_idx"] = last_time_idx + step
            f_row["seasonal_strength"] = float(season_lookup.get((group_id, f_month), 0.0))
            f_row["split"] = "future"
            future_rows.append(f_row)

    df_future = pd.concat([df_hist, pd.DataFrame(future_rows)], ignore_index=True)
    df_future = df_future.sort_values(["group_id", "time_idx"]).reset_index(drop=True)

    future_ds = TimeSeriesDataSet.from_dataset(
        training_ds, df_future, predict=True, stop_randomization=True
    )
    future_dl = future_ds.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)

    raw_future = model.predict(future_dl, mode="raw", return_index=True)
    pred_tensor = raw_future.output.prediction.detach().cpu().numpy()
    idx_df = raw_future.index.reset_index(drop=True)

    p10 = np.clip(pred_tensor[:, :, 1], 0.0, None)
    p50 = np.clip(pred_tensor[:, :, 3], 0.0, None)
    p90 = np.clip(pred_tensor[:, :, 5], 0.0, None)

    meta_lookup = df_hist.drop_duplicates("group_id").set_index("group_id")[["country", "coffee_type"]]

    records = []
    for i in range(p50.shape[0]):
        gid = str(idx_df.loc[i, "group_id"])
        meta = meta_lookup.loc[gid]
        for h in range(horizon):
            f_date = last_date + pd.DateOffset(months=h + 1)
            records.append({
                "group_id": gid,
                "country": meta["country"],
                "coffee_type": meta["coffee_type"],
                "date": f_date.strftime("%Y-%m-%d"),
                "horizon": h + 1,
                "predicted": round(float(p50[i, h]), 2),
                "p10": round(float(p10[i, h]), 2),
                "p90": round(float(p90[i, h]), 2),
            })

    future_df = pd.DataFrame(records).sort_values(["group_id", "horizon"]).reset_index(drop=True)
    future_df.to_csv(config.TFT_FUTURE_FORECAST_FILE, index=False)
    print(f"✅ Future forecast ({horizon} bulan) saved: {config.TFT_FUTURE_FORECAST_FILE} ({len(future_df)} rows)")
    return future_df


def plot_training_loss(loss_df: pd.DataFrame, save_path: Path = None):
    """Plot kurva Training Loss vs Validation Loss per epoch."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(loss_df["epoch"], loss_df["train_loss"], label="Training Loss", lw=2.2, color="#1976D2")
    ax.plot(loss_df["epoch"], loss_df["val_loss"], label="Validation Loss", lw=2.2, color="#F57C00")
    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Quantile Loss", fontsize=12)
    ax.set_title("Training vs Validation Loss (TFT)", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def plot_variable_importance(imp_df: pd.DataFrame, top_n: int = 10, save_path: Path = None):
    """Plot Variable Importance dari VSN TFT."""
    top_df = imp_df.head(top_n).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    colors = plt.cm.viridis(np.linspace(0.25, 0.85, len(top_df)))
    bars = ax.barh(top_df["feature"], top_df["importance"], color=colors)
    ax.set_xlabel("Importance Weight", fontsize=12)
    ax.set_ylabel("Features", fontsize=12)
    ax.set_title("Variable Importance (TFT Variable Selection Network)", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    max_w = top_df["importance"].max()
    for bar, val in zip(bars, top_df["importance"]):
        ax.text(bar.get_width() + max_w * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max_w * 1.15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def plot_predictions(preds_df: pd.DataFrame, n_samples: int = 6, save_path: Path = None):
    """Plot prediksi TFT vs aktual untuk top 6 pasar ekspor berdasarkan total nilai aktual."""
    top_groups = (
        preds_df.groupby("group_id")["actual"]
        .sum()
        .sort_values(ascending=False)
        .head(n_samples)
        .index.tolist()
    )

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, (ax, gid) in enumerate(zip(axes.ravel(), top_groups)):
        g_df = preds_df[preds_df["group_id"] == gid].sort_values("horizon")
        dates = pd.to_datetime(g_df["date"]).dt.strftime("%b %y")
        ax.fill_between(range(len(g_df)), g_df["p10"], g_df["p90"],
                        color="#E53935", alpha=0.14, label="Interval P10–P90")
        ax.plot(range(len(g_df)), g_df["actual"], "b.-", label="Aktual", lw=2.2, markersize=8)
        ax.plot(range(len(g_df)), g_df["predicted"], "r.--", label="Prediksi TFT", lw=2.2, markersize=8)
        title = gid.replace("__", " — ")
        ax.set_title(title, fontweight="bold", fontsize=12)
        ax.set_xticks(range(len(g_df)))
        ax.set_xticklabels(dates, fontsize=9)
        ax.set_ylabel("Nilai Ekspor (USD)")
        ax.legend(fontsize=8.5)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Prediksi TFT vs Aktual pada Test Set (Mei–Okt 2023)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def run_tft_pipeline(df: pd.DataFrame, cluster_map=None) -> dict:
    print("=" * 60 + "\n🧠 TFT PIPELINE\n" + "=" * 60)
    pl.seed_everything(config.RANDOM_SEED, workers=True)

    df_prepared = prepare_tft_data(df, cluster_map)
    training_ds, validation_ds, test_ds, train_dl, val_dl, test_dl = create_datasets(df_prepared)
    model = build_tft_model(training_ds)
    trainer, loss_df = train_tft(model, train_dl, val_dl)

    best_model = TemporalFusionTransformer.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    best_model.eval()

    # Evaluasi pada unseen test set (2023-05 s.d. 2023-10)
    preds_df, raw = predict_tft_dataframe(best_model, test_dl, df_prepared)

    # Ekstraksi VSN variable importance & future forecast
    imp_df = extract_variable_importance(best_model, raw.output)
    future_df = forecast_future_tft(best_model, training_ds, df_prepared, horizon=config.TFT_MAX_PREDICTION_LENGTH)

    # Plots
    plot_dir = config.RESULTS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_training_loss(loss_df, save_path=plot_dir / "training_loss.png")
    plot_variable_importance(imp_df, top_n=10, save_path=plot_dir / "variable_importance.png")
    plot_predictions(preds_df, save_path=plot_dir / "tft_predictions.png")

    print("\n✅ TFT Pipeline selesai!")
    return {
        "model": best_model,
        "trainer": trainer,
        "predictions_df": preds_df,
        "predictions": {
            "predictions": preds_df["predicted"].values,
            "actuals": preds_df["actual"].values,
        },
        "importance_df": imp_df,
        "loss_df": loss_df,
        "future_df": future_df,
        "training_dataset": training_ds,
        "train_dataloader": train_dl,
        "val_dataloader": val_dl,
        "test_dataloader": test_dl,
    }


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    cluster_map = None
    if config.CLUSTERING_RESULTS_FILE.exists():
        cdf = pd.read_csv(config.CLUSTERING_RESULTS_FILE)
        cluster_map = dict(zip(cdf["country"], cdf["cluster"]))
    run_tft_pipeline(df, cluster_map)

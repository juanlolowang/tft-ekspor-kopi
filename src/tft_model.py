"""
TFT Model — Temporal Fusion Transformer untuk Prediksi Ekspor Kopi
====================================================================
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
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def prepare_tft_data(df, cluster_map=None):
    df = df.copy()
    if cluster_map:
        df["cluster_id"] = df["country"].map(cluster_map).astype(str)
    else:
        df["cluster_id"] = "0"
    df["time_idx"] = df["time_idx"].astype(int)
    df["value_usd"] = df["value_usd"].astype(float)
    for col in ["country", "coffee_type", "cluster_id"]:
        df[col] = df[col].astype(str)
    df = df.sort_values(["group_id", "time_idx"]).reset_index(drop=True)
    return df


def create_datasets(df):
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"].isin(["train", "val"])].copy()
    max_encoder = config.TFT_MAX_ENCODER_LENGTH
    max_prediction = config.TFT_MAX_PREDICTION_LENGTH
    training_cutoff = train_df["time_idx"].max() - max_prediction

    training = TimeSeriesDataSet(
        train_df[train_df["time_idx"] <= training_cutoff],
        time_idx="time_idx", target="value_usd", group_ids=["group_id"],
        min_encoder_length=max_encoder // 2, max_encoder_length=max_encoder,
        min_prediction_length=1, max_prediction_length=max_prediction,
        static_categoricals=["country", "coffee_type", "cluster_id"],
        time_varying_known_reals=["time_idx", "month", "quarter", "global_coffee_price", "usd_idr_rate"],
        time_varying_unknown_reals=[
            "value_usd", "volume_kg", "price_per_kg",
            "volume_rolling_3m", "volume_rolling_6m", "volume_rolling_12m",
            "yoy_growth", "mom_growth", "volume_log", "volume_share"
        ],
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation="softplus"),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(training, val_df, predict=True, stop_randomization=True)
    train_dl = training.to_dataloader(train=True, batch_size=config.TFT_BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)
    print(f"✅ Datasets: train={len(training)}, val={len(validation)}")
    return training, validation, train_dl, val_dl


def build_tft_model(training_dataset):
    model = TemporalFusionTransformer.from_dataset(
        training_dataset, learning_rate=config.TFT_LEARNING_RATE,
        hidden_size=config.TFT_HIDDEN_SIZE, attention_head_size=config.TFT_ATTENTION_HEAD_SIZE,
        dropout=config.TFT_DROPOUT, hidden_continuous_size=32, output_size=7,
        loss=QuantileLoss(), log_interval=10, reduce_on_plateau_patience=5,
    )
    print(f"🧠 TFT: {sum(p.numel() for p in model.parameters()):,} params")
    return model


def train_tft(model, train_dl, val_dl):
    early_stop = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=config.TFT_EARLY_STOP_PATIENCE, mode="min")
    checkpoint = ModelCheckpoint(dirpath=str(config.MODEL_DIR), filename="tft-{epoch:02d}-{val_loss:.4f}", monitor="val_loss", mode="min", save_top_k=1)
    trainer = pl.Trainer(
        max_epochs=config.TFT_MAX_EPOCHS, accelerator="auto", devices=1,
        gradient_clip_val=config.TFT_GRADIENT_CLIP, callbacks=[early_stop, checkpoint],
        enable_progress_bar=True, log_every_n_steps=10,
    )
    print("\n🚀 Training TFT...")
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
    print(f"✅ Best val_loss: {checkpoint.best_model_score:.4f}")
    return trainer


def predict_tft(model, dataloader):
    raw = model.predict(dataloader, return_x=True, return_y=True)
    pred = raw.output.cpu().numpy()
    actual = raw.y[0].cpu().numpy() if isinstance(raw.y, tuple) else raw.y.cpu().numpy()
    return {"predictions": pred, "actuals": actual, "raw": raw}


def plot_predictions(predictions, n_samples=6, save_path=None):
    pred, actual = predictions["predictions"], predictions["actuals"]
    n_samples = min(n_samples, len(pred))
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for i, ax in enumerate(axes.ravel()[:n_samples]):
        h = range(1, len(actual[i]) + 1)
        ax.plot(h, actual[i], "b.-", label="Aktual", lw=2)
        ax.plot(h, pred[i], "r.--", label="Prediksi TFT", lw=2)
        ax.set_title(f"Sampel {i+1}", fontweight="bold")
        ax.set_xlabel("Horizon (bulan)")
        ax.set_ylabel("Nilai Ekspor (USD)")
        ax.legend(); ax.grid(True, alpha=0.3)
    plt.suptitle("Prediksi TFT vs Aktual", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def run_tft_pipeline(df, cluster_map=None):
    print("=" * 60 + "\n🧠 TFT PIPELINE\n" + "=" * 60)
    df_prepared = prepare_tft_data(df, cluster_map)
    training_ds, validation_ds, train_dl, val_dl = create_datasets(df_prepared)
    model = build_tft_model(training_ds)
    trainer = train_tft(model, train_dl, val_dl)
    best_model = TemporalFusionTransformer.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    predictions = predict_tft(best_model, val_dl)
    plot_dir = config.RESULTS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_predictions(predictions, save_path=plot_dir / "tft_predictions.png")
    print("\n✅ TFT Pipeline selesai!")
    return {"model": best_model, "trainer": trainer, "predictions": predictions,
            "training_dataset": training_ds, "train_dataloader": train_dl, "val_dataloader": val_dl}


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    cluster_map = None
    if config.CLUSTERING_RESULTS_FILE.exists():
        cdf = pd.read_csv(config.CLUSTERING_RESULTS_FILE)
        cluster_map = dict(zip(cdf["country"], cdf["cluster"]))
    run_tft_pipeline(df, cluster_map)

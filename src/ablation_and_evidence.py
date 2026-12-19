"""
Ablation Study & Empirical Evidence Generator
===============================================
Menghasilkan seluruh bukti empiris untuk mempertahankan laporan penelitian & revisi jurnal:
1. Controlled Ablation Study: TFT + cluster_id vs TFT tanpa cluster_id (seed, split, hyperparameter identik)
2. Validasi Clustering (Silhouette & Inertia K=2..7) + cek stabilitas train-only DTW (ARI & agreement %)
3. Statistik ekonomi per kluster (volume ton, FOB USD, pangsa %, pertumbuhan 2014–2020 vs 2021–2024)
4. Breakdown error per horizon (H1–H6), per kluster, dan top-10 negara untuk seluruh model
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from src.tft_model import LossHistoryCallback, prepare_tft_data


def _metrics(actual, predicted) -> dict:
    a = np.asarray(actual, dtype=float).flatten()
    p = np.asarray(predicted, dtype=float).flatten()
    return {
        "MAE": round(float(mean_absolute_error(a, p)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(a, p))), 2),
        "R2": round(float(r2_score(a, p)), 4),
    }


def run_ablation_no_cluster(df: pd.DataFrame, cluster_df: pd.DataFrame):
    """Latih TFT IDENTIK tanpa static covariate cluster_id dan bandingkan pada 684 baris test yang sama."""
    print("=" * 60)
    print("🧪 STEP 1: Controlled Ablation Study (TFT w/o cluster_id)")
    print("=" * 60)

    pl.seed_everything(config.RANDOM_SEED, workers=True)
    cluster_map = dict(zip(cluster_df["country"], cluster_df["cluster"]))
    df_prep = prepare_tft_data(df, cluster_map)

    max_encoder = config.TFT_MAX_ENCODER_LENGTH
    max_prediction = config.TFT_MAX_PREDICTION_LENGTH
    train_max_idx = int(df_prep[df_prep["split"] == "train"]["time_idx"].max())
    val_max_idx = int(df_prep[df_prep["split"] == "val"]["time_idx"].max())
    test_eval_end_idx = val_max_idx + max_prediction

    train_df = df_prep[df_prep["time_idx"] <= train_max_idx].copy()
    val_df = df_prep[df_prep["time_idx"] <= val_max_idx].copy()
    test_df = df_prep[df_prep["time_idx"] <= test_eval_end_idx].copy()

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
    cov_to_scale = [c for c in (known_reals + unknown_reals) if c not in {"time_idx", "value_usd"}]
    scalers = {c: MinMaxScaler(feature_range=(0, 1)) for c in cov_to_scale}

    # Satu-satunya perbedaan: cluster_id DIHAPUS dari static_categoricals
    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target="value_usd",
        group_ids=["group_id"],
        min_encoder_length=max_encoder // 2,
        max_encoder_length=max_encoder,
        min_prediction_length=1,
        max_prediction_length=max_prediction,
        static_categoricals=["country", "coffee_type"],
        time_varying_known_reals=known_reals,
        time_varying_unknown_reals=unknown_reals,
        scalers=scalers,
        target_normalizer=GroupNormalizer(groups=["group_id"], transformation="log1p"),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(
        training, val_df, min_prediction_idx=train_max_idx + 1, stop_randomization=True
    )
    test_ds = TimeSeriesDataSet.from_dataset(
        training, test_df, predict=True, stop_randomization=True
    )

    train_dl = training.to_dataloader(train=True, batch_size=config.TFT_BATCH_SIZE, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)
    test_dl = test_ds.to_dataloader(train=False, batch_size=config.TFT_BATCH_SIZE * 2, num_workers=0)

    model = TemporalFusionTransformer.from_dataset(
        training,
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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"🧠 TFT (w/o cluster_id) params: {n_params:,}")

    ckpt_path = config.MODEL_DIR / "tft_no_cluster.ckpt"
    if ckpt_path.exists():
        ckpt_path.unlink()

    early_stop = EarlyStopping(
        monitor="val_loss", min_delta=1e-4, patience=config.TFT_EARLY_STOP_PATIENCE, mode="min"
    )
    checkpoint = ModelCheckpoint(
        dirpath=str(config.MODEL_DIR),
        filename="tft_no_cluster",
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
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    loss_df = pd.DataFrame(loss_cb.history)
    best_epoch = int(loss_df.loc[loss_df["val_loss"].idxmin(), "epoch"]) if len(loss_df) else -1
    best_val = float(checkpoint.best_model_score)
    print(f"✅ Ablation TFT best val_loss: {best_val:.4f} (best_epoch={best_epoch}, stopped={len(loss_df)})")

    best_model = TemporalFusionTransformer.load_from_checkpoint(checkpoint.best_model_path)
    best_model.eval()
    raw = best_model.predict(test_dl, mode="raw", return_x=True, return_index=True)
    pred_tensor = raw.output.prediction.detach().cpu().numpy()
    idx_df = raw.index.reset_index(drop=True)

    p10 = np.clip(pred_tensor[:, :, 1], 0.0, None)
    p50 = np.clip(pred_tensor[:, :, 3], 0.0, None)
    p90 = np.clip(pred_tensor[:, :, 5], 0.0, None)

    lookup = df_prep.set_index(["group_id", "time_idx"])[["country", "coffee_type", "date", "value_usd"]]
    records = []
    for i in range(p50.shape[0]):
        gid = str(idx_df.loc[i, "group_id"])
        start_idx = int(idx_df.loc[i, "time_idx"])
        for h in range(p50.shape[1]):
            t_idx = start_idx + h
            if (gid, t_idx) not in lookup.index:
                continue
            row = lookup.loc[(gid, t_idx)]
            records.append({
                "group_id": gid,
                "country": row["country"],
                "coffee_type": row["coffee_type"],
                "date": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
                "horizon": h + 1,
                "actual": round(float(row["value_usd"]), 2),
                "predicted": round(float(p50[i, h]), 2),
                "p10": round(float(p10[i, h]), 2),
                "p90": round(float(p90[i, h]), 2),
            })

    no_cl_preds = pd.DataFrame(records).sort_values(["group_id", "horizon"]).reset_index(drop=True)
    out_preds = config.RESULTS_DIR / "tft_ablation_no_cluster_predictions.csv"
    no_cl_preds.to_csv(out_preds, index=False)
    print(f"   Saved: {out_preds} ({len(no_cl_preds)} rows)")

    # Bandingkan TFT + Cluster vs TFT w/o Cluster
    with_cl_preds = pd.read_csv(config.TFT_PREDICTIONS_FILE)
    assert set(zip(with_cl_preds["group_id"], with_cl_preds["date"])) == set(
        zip(no_cl_preds["group_id"], no_cl_preds["date"])
    ), "Alignment mismatch between TFT+Cluster and TFT w/o Cluster!"

    w_m = with_cl_preds.merge(cluster_df[["country", "cluster"]], on="country", how="left")
    n_m = no_cl_preds.merge(cluster_df[["country", "cluster"]], on="country", how="left")

    ablation_rows = []
    for scope, w_sub, n_sub in [
        ("Overall (n=684)", w_m, n_m),
        ("Cluster 1 — Primary Markets (n=444)", w_m[w_m["cluster"] == 0], n_m[n_m["cluster"] == 0]),
        ("Cluster 2 — Emerging Markets (n=240)", w_m[w_m["cluster"] == 1], n_m[n_m["cluster"] == 1]),
    ]:
        mw = _metrics(w_sub["actual"], w_sub["predicted"])
        mn = _metrics(n_sub["actual"], n_sub["predicted"])
        ablation_rows.append({
            "Scope": scope,
            "Model": "TFT + Cluster",
            "MAE": mw["MAE"],
            "RMSE": mw["RMSE"],
            "R2": mw["R2"],
            "Params": 123634,
        })
        ablation_rows.append({
            "Scope": scope,
            "Model": "TFT w/o Cluster",
            "MAE": mn["MAE"],
            "RMSE": mn["RMSE"],
            "R2": mn["R2"],
            "Params": n_params,
        })

    abl_df = pd.DataFrame(ablation_rows)
    out_abl = config.RESULTS_DIR / "ablation_results.csv"
    abl_df.to_csv(out_abl, index=False)
    print(f"\n✅ Ablation results saved: {out_abl}")
    print(abl_df.to_string(index=False))

    # Simpan metadata training ablation
    meta_df = pd.DataFrame([{
        "model": "TFT w/o Cluster",
        "params": n_params,
        "best_val_loss": round(best_val, 4),
        "best_epoch": best_epoch,
        "stopped_epoch": len(loss_df),
    }])
    meta_df.to_csv(config.RESULTS_DIR / "ablation_training_meta.csv", index=False)
    return no_cl_preds, abl_df


def run_clustering_validation_and_stats(df: pd.DataFrame, cluster_df: pd.DataFrame):
    """Ekstrak Silhouette K=2..7, cek stabilitas train-only DTW (ARI), dan statistik ekonomi kluster."""
    print("\n" + "=" * 60)
    print("📊 STEP 2: Clustering Validation & Economic Statistics")
    print("=" * 60)

    with open(config.MODEL_DIR / "clustering_model.pkl", "rb") as f:
        cm = pickle.load(f)

    # 1. Tabel Silhouette & Inertia K=2..7
    ks = cm["k_search_results"]
    val_df = pd.DataFrame({
        "K": ks["k_range"],
        "Silhouette_Score": [round(float(x), 4) for x in ks["silhouette_scores"]],
        "Inertia": [round(float(x), 4) for x in ks["inertias"]],
        "Selected": [k == ks["optimal_k"] for k in ks["k_range"]],
    })
    val_out = config.RESULTS_DIR / "clustering_validation.csv"
    val_df.to_csv(val_out, index=False)
    print(f"✅ Clustering validation saved: {val_out}")
    print(val_df.to_string(index=False))

    # 2. Cek stabilitas DTW K-Means jika HANYA di-fit pada split train (2014-01..2021-08)
    train_df = df[df["split"] == "train"]
    agg_tr = train_df.groupby(["date", "country"])["value_usd"].sum().reset_index()
    pivot_tr = agg_tr.pivot(index="country", columns="date", values="value_usd").fillna(0)
    country_order = cm["country_names"]
    pivot_tr = pivot_tr.reindex(country_order).fillna(0)

    ts_tr = pivot_tr.values.reshape(len(country_order), -1, 1)
    ts_tr_scaled = TimeSeriesScalerMeanVariance().fit_transform(ts_tr)
    model_tr = TimeSeriesKMeans(
        n_clusters=2,
        metric=config.DTW_METRIC,
        max_iter=30,
        random_state=config.CLUSTERING_RANDOM_STATE,
        verbose=0,
    )
    labels_tr = model_tr.fit_predict(ts_tr_scaled)
    labels_full = np.asarray(cm["labels"], dtype=int)

    # Sejajarkan label train-only agar Cluster 0 berisi United States
    if "United States" in country_order:
        usa_idx = country_order.index("United States")
        if int(labels_tr[usa_idx]) != 0:
            labels_tr = 1 - labels_tr

    ari = adjusted_rand_score(labels_full, labels_tr)
    agreement_pct = float(np.mean(labels_full == labels_tr) * 100.0)
    n_agree = int(np.sum(labels_full == labels_tr))
    stability_df = pd.DataFrame([{
        "full_period": "2014-01 to 2024-12",
        "train_only_period": "2014-01 to 2021-08",
        "n_countries": len(country_order),
        "n_matching_countries": n_agree,
        "agreement_pct": round(agreement_pct, 2),
        "adjusted_rand_index": round(float(ari), 4),
        "train_cluster_1_n": int(np.sum(labels_tr == 0)),
        "train_cluster_2_n": int(np.sum(labels_tr == 1)),
    }])
    stab_out = config.RESULTS_DIR / "clustering_stability_train_only.csv"
    stability_df.to_csv(stab_out, index=False)
    print(f"\n✅ Train-only clustering stability saved: {stab_out}")
    print(stability_df.to_string(index=False))

    # 3. Statistik ekonomi per kluster (2014–2024)
    dm = df.merge(cluster_df[["country", "cluster", "cluster_name"]], on="country", how="left")
    total_fob = float(dm["value_usd"].sum())
    total_vol = float(dm["volume_ton"].sum())

    econ_rows = []
    for cl in sorted(dm["cluster"].unique()):
        sub = dm[dm["cluster"] == cl]
        n_c = int(sub["country"].nunique())
        vol = float(sub["volume_ton"].sum())
        fob = float(sub["value_usd"].sum())
        ann_2014_2020 = float(sub[sub["year"] <= 2020].groupby("year")["value_usd"].sum().mean())
        ann_2021_2024 = float(sub[sub["year"] >= 2021].groupby("year")["value_usd"].sum().mean())
        growth_pct = (ann_2021_2024 - ann_2014_2020) / ann_2014_2020 * 100.0
        # Koefisien variasi FOB bulanan agregat kluster
        monthly_fob = sub.groupby("date")["value_usd"].sum()
        cv_pct = float(monthly_fob.std() / monthly_fob.mean() * 100.0)
        top5 = sub.groupby("country")["value_usd"].sum().sort_values(ascending=False).head(5).index.tolist()
        econ_rows.append({
            "cluster": int(cl),
            "cluster_name": sub["cluster_name"].iloc[0],
            "n_countries": n_c,
            "country_share_pct": round(n_c / 57 * 100.0, 2),
            "total_volume_ton": round(vol, 2),
            "volume_share_pct": round(vol / total_vol * 100.0, 2),
            "total_fob_usd": round(fob, 2),
            "fob_share_pct": round(fob / total_fob * 100.0, 2),
            "mean_fob_per_country_usd": round(fob / n_c, 2),
            "avg_annual_fob_2014_2020": round(ann_2014_2020, 2),
            "avg_annual_fob_2021_2024": round(ann_2021_2024, 2),
            "fob_growth_pct": round(growth_pct, 2),
            "monthly_cv_pct": round(cv_pct, 2),
            "top_5_countries": ", ".join(top5),
        })

    econ_df = pd.DataFrame(econ_rows)
    econ_out = config.RESULTS_DIR / "cluster_economic_stats.csv"
    econ_df.to_csv(econ_out, index=False)
    print(f"\n✅ Cluster economic stats saved: {econ_out}")
    print(econ_df.to_string(index=False))


def run_error_breakdowns(cluster_df: pd.DataFrame, no_cl_preds: pd.DataFrame):
    """Buat tabel breakdown error per horizon, per kluster, dan top-10 negara."""
    print("\n" + "=" * 60)
    print("📈 STEP 3: Per-Horizon, Per-Cluster, & Top-Country Error Breakdowns")
    print("=" * 60)

    tft_p = pd.read_csv(config.TFT_PREDICTIONS_FILE)
    base_p = pd.read_csv(config.RESULTS_DIR / "baseline_results.csv")
    sar_p = base_p[base_p["model"] == "SARIMA"].copy()
    lstm_p = base_p[base_p["model"] == "LSTM"].copy()

    for df_m in [tft_p, no_cl_preds, sar_p, lstm_p]:
        if "country" not in df_m.columns:
            df_m["country"] = df_m["group_id"].str.split("__").str[0]

    models = [
        ("TFT + Cluster", tft_p),
        ("TFT w/o Cluster", no_cl_preds),
        ("SARIMA", sar_p),
        ("LSTM", lstm_p),
    ]

    # 1. Per horizon H1..H6
    h_rows = []
    for h in sorted(tft_p["horizon"].unique()):
        h_date = tft_p[tft_p["horizon"] == h]["date"].iloc[0]
        for m_name, m_df in models:
            sub = m_df[m_df["horizon"] == h]
            m = _metrics(sub["actual"], sub["predicted"])
            h_rows.append({"Horizon": int(h), "Date": h_date, "Model": m_name, **m})
    h_df = pd.DataFrame(h_rows)
    h_out = config.RESULTS_DIR / "horizon_metrics.csv"
    h_df.to_csv(h_out, index=False)
    print(f"✅ Horizon metrics saved: {h_out}")

    # 2. Per cluster
    c_rows = []
    for cl, cl_label in [(0, "Cluster 1 (Primary Markets)"), (1, "Cluster 2 (Emerging Markets)")]:
        for m_name, m_df in models:
            mc = m_df.merge(cluster_df[["country", "cluster"]], on="country", how="left")
            sub = mc[mc["cluster"] == cl]
            m = _metrics(sub["actual"], sub["predicted"])
            c_rows.append({"Cluster": cl_label, "n": len(sub), "Model": m_name, **m})
    c_df = pd.DataFrame(c_rows)
    c_out = config.RESULTS_DIR / "cluster_model_metrics.csv"
    c_df.to_csv(c_out, index=False)
    print(f"✅ Cluster model metrics saved: {c_out}")
    print(c_df.to_string(index=False))

    # 3. Top-10 negara TFT vs SARIMA vs LSTM
    top10 = (
        tft_p.groupby("country")["actual"].sum().sort_values(ascending=False).head(10).index.tolist()
    )
    tc_rows = []
    for country in top10:
        t_sub = tft_p[tft_p["country"] == country]
        s_sub = sar_p[sar_p["country"] == country]
        l_sub = lstm_p[lstm_p["country"] == country]
        mt = _metrics(t_sub["actual"], t_sub["predicted"])
        ms = _metrics(s_sub["actual"], s_sub["predicted"])
        ml = _metrics(l_sub["actual"], l_sub["predicted"])
        cl_val = int(cluster_df.loc[cluster_df["country"] == country, "cluster"].iloc[0]) + 1
        tc_rows.append({
            "Country": country,
            "Cluster": cl_val,
            "Test_Total_FOB_USD": round(float(t_sub["actual"].sum()), 2),
            "TFT_MAE": mt["MAE"],
            "TFT_RMSE": mt["RMSE"],
            "TFT_R2": mt["R2"],
            "SARIMA_MAE": ms["MAE"],
            "LSTM_MAE": ml["MAE"],
        })
    tc_df = pd.DataFrame(tc_rows)
    tc_out = config.RESULTS_DIR / "top_country_tft_metrics.csv"
    tc_df.to_csv(tc_out, index=False)
    print(f"\n✅ Top-10 country metrics saved: {tc_out}")
    print(tc_df.to_string(index=False))


def main():
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    cluster_df = pd.read_csv(config.CLUSTERING_RESULTS_FILE)
    no_cl_preds, _ = run_ablation_no_cluster(df, cluster_df)
    run_clustering_validation_and_stats(df, cluster_df)
    run_error_breakdowns(cluster_df, no_cl_preds)
    print("\n🎉 ALL ABLATION & EVIDENCE OUTPUTS COMPLETE!")


if __name__ == "__main__":
    main()

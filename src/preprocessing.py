"""
Preprocessing Pipeline — Cleaning, Feature Engineering, Min-Max Scaling & Splitting
=====================================================================================
Sesuai Metodologi Laporan Penelitian:
1. Pembersihan data (ganti koma ke titik desimal, hapus duplikat)
2. Interpolasi linier per grup untuk missing values
3. Outlier capping (IQR dihitung hanya dari rentang train untuk cegah leakage)
4. Feature engineering (rolling, lag, growth rate, seasonal strength dari train)
5. Pembagian temporal train/val/test (70% / 15% / 15%)
6. Normalisasi Min-Max Scaling [0, 1] fit strictly pada train set
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings

from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_raw_data() -> pd.DataFrame:
    """Load dataset mentah dari CSV, standarisasi desimal, dan hapus duplikat."""
    df = pd.read_csv(config.RAW_DATA_FILE, parse_dates=["date"])

    # Sesuai Metodologi Laporan Bab III: Mengganti koma dengan titik desimal
    for col in df.columns:
        if df[col].dtype == object and col not in ["country", "coffee_type", "date", "group_id", "split"]:
            try:
                df[col] = df[col].str.replace(",", ".").astype(float)
            except (ValueError, AttributeError):
                pass

    # Hapus baris duplikat sesuai Metodologi Laporan Bab III
    before_dup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    removed_dup = before_dup - len(df)

    # Pastikan urutan kronologis per grup
    df = df.sort_values(["country", "coffee_type", "date"]).reset_index(drop=True)

    print(f"📂 Data loaded: {df.shape} (duplikat dihapus: {removed_dup})")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values sesuai Metodologi Laporan Bab III & IV:
    1. Interpolasi linier per country-coffee_type group terlebih dahulu
    2. Fallback ffill/bfill per group untuk nilai di ujung series
    3. Fill 0 jika seluruh group kosong
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Interpolasi linier per group terlebih dahulu
    df[numeric_cols] = df.groupby(["country", "coffee_type"])[numeric_cols].transform(
        lambda x: x.interpolate(method="linear")
    )

    # Fallback forward/backward fill per group (ujung series)
    df[numeric_cols] = df.groupby(["country", "coffee_type"])[numeric_cols].transform(
        lambda x: x.ffill().bfill()
    )

    # Final fallback jika masih ada NaN
    df[numeric_cols] = df[numeric_cols].fillna(0)

    print(f"   Missing values handled (linear interpolation). Remaining NaN: {df.isna().sum().sum()}")
    return df


def _get_train_end_date(df: pd.DataFrame) -> pd.Timestamp:
    """Hitung batas akhir tanggal train berdasarkan config.TRAIN_RATIO."""
    unique_dates = sorted(df["date"].unique())
    train_end_idx = int(len(unique_dates) * config.TRAIN_RATIO)
    return unique_dates[train_end_idx - 1]


def remove_outliers_iqr(df: pd.DataFrame, column: str = "volume_ton", factor: float = 3.0) -> pd.DataFrame:
    """
    Deteksi & cap outlier menggunakan IQR method per group.
    Batas Q1/Q3 dihitung HANYA dari rentang data train untuk mencegah data leakage.
    value_usd disesuaikan secara proporsional ketika volume_ton di-cap.
    """
    df = df.copy()
    train_end_date = _get_train_end_date(df)
    train_mask = df["date"] <= train_end_date

    # Hitung batas IQR hanya dari data train per group
    stats = (
        df.loc[train_mask]
        .groupby(["country", "coffee_type"])[column]
        .agg(
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
        )
        .reset_index()
    )
    stats["iqr"] = stats["q3"] - stats["q1"]
    stats["lower"] = (stats["q1"] - factor * stats["iqr"]).clip(lower=0)
    stats["upper"] = stats["q3"] + factor * stats["iqr"]

    # Hanya cap outlier pada train jika upper > 0 agar lonjakan/pertumbuhan masa depan (val/test) tidak terpotong
    df = df.merge(stats[["country", "coffee_type", "lower", "upper"]], on=["country", "coffee_type"], how="left")
    orig_vol = df[column].copy()
    cap_mask = train_mask & (df["upper"] > 0)
    df.loc[cap_mask, column] = df.loc[cap_mask, column].clip(
        lower=df.loc[cap_mask, "lower"],
        upper=df.loc[cap_mask, "upper"],
    )

    # Sesuaikan value_usd secara proporsional bila volume berubah
    changed_mask = cap_mask & (orig_vol > 0) & ((df[column] - orig_vol).abs() > 1e-9)
    n_capped = int(changed_mask.sum())
    if n_capped > 0 and "value_usd" in df.columns:
        ratio = df.loc[changed_mask, column] / orig_vol.loc[changed_mask]
        df.loc[changed_mask, "value_usd"] = (df.loc[changed_mask, "value_usd"] * ratio).round(2)

    df = df.drop(columns=["lower", "upper"])
    print(f"   Outlier capping applied on train (IQR factor={factor}, capped rows={n_capped})")
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah rolling average features per group."""
    df = df.copy()

    for window in config.ROLLING_WINDOWS:
        col_name = f"volume_rolling_{window}m"
        df[col_name] = df.groupby(["country", "coffee_type"])["volume_ton"].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )

    print(f"   Rolling features added: {config.ROLLING_WINDOWS}")
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah lag features per group."""
    df = df.copy()

    for lag in config.LAG_PERIODS:
        col_name = f"volume_lag_{lag}"
        df[col_name] = df.groupby(["country", "coffee_type"])["volume_ton"].transform(
            lambda x: x.shift(lag)
        )

    # Fill NaN awal series dengan nilai volume asli
    for lag in config.LAG_PERIODS:
        col_name = f"volume_lag_{lag}"
        df[col_name] = df[col_name].fillna(df["volume_ton"])

    print(f"   Lag features added: {config.LAG_PERIODS}")
    return df


def add_growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah Year-over-Year dan Month-over-Month growth rate."""
    df = df.copy()

    df["yoy_growth"] = df.groupby(["country", "coffee_type"])["volume_ton"].transform(
        lambda x: x.pct_change(periods=12)
    )
    df["yoy_growth"] = df["yoy_growth"].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 5)

    df["mom_growth"] = df.groupby(["country", "coffee_type"])["volume_ton"].transform(
        lambda x: x.pct_change(periods=1)
    )
    df["mom_growth"] = df["mom_growth"].replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 5)

    print("   Growth rate features added (YoY, MoM)")
    return df


def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah time_idx (integer terurut) dan group_id untuk pytorch-forecasting."""
    df = df.copy()

    unique_dates = df["date"].sort_values().unique()
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    df["time_idx"] = df["date"].map(date_to_idx)
    df["group_id"] = df["country"] + "__" + df["coffee_type"]

    print(f"   Time index added: 0 — {df['time_idx'].max()}")
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah fitur turunan tanpa data leakage."""
    df = df.copy()
    train_end_date = _get_train_end_date(df)
    train_df = df[df["date"] <= train_end_date]

    # Log volume (stabilkan variansi)
    df["volume_log"] = np.log1p(df["volume_ton"].clip(lower=0))

    # Value per kg ratio terhadap harga kopi global (keduanya USD/kg!)
    df["price_ratio"] = df["price_per_kg"] / df["global_coffee_price"].clip(lower=0.5)

    # Volume share per negara terhadap total bulanan
    monthly_total = df.groupby("date")["volume_ton"].transform("sum")
    df["volume_share"] = df["volume_ton"] / monthly_total.clip(lower=1e-6)

    # Seasonal strength indicator — dihitung HANYA dari train split agar bebas leakage
    monthly_avg = (
        train_df.groupby(["country", "coffee_type", "month"])["volume_ton"]
        .mean()
        .reset_index(name="monthly_avg_train")
    )
    overall_avg = (
        train_df.groupby(["country", "coffee_type"])["volume_ton"]
        .mean()
        .reset_index(name="overall_avg_train")
    )
    season_map = monthly_avg.merge(overall_avg, on=["country", "coffee_type"], how="left")
    season_map["seasonal_strength"] = np.where(
        season_map["overall_avg_train"] > 0,
        (season_map["monthly_avg_train"] / season_map["overall_avg_train"]) - 1.0,
        0.0,
    )

    df = df.merge(
        season_map[["country", "coffee_type", "month", "seasonal_strength"]],
        on=["country", "coffee_type", "month"],
        how="left",
    )
    df["seasonal_strength"] = df["seasonal_strength"].fillna(0.0)

    print("   Derived features added (log, price_ratio, volume_share, leak-free seasonal_strength)")
    return df


def split_data(df: pd.DataFrame) -> dict:
    """Split data temporal: train/val/test (70% / 15% / 15%) secara kronologis."""
    df = df.copy()

    unique_dates = sorted(df["date"].unique())
    n_dates = len(unique_dates)

    train_end_idx = int(n_dates * config.TRAIN_RATIO)
    val_end_idx = int(n_dates * (config.TRAIN_RATIO + config.VAL_RATIO))

    train_end_date = unique_dates[train_end_idx - 1]
    val_end_date = unique_dates[val_end_idx - 1]

    df_train = df[df["date"] <= train_end_date].copy()
    df_val = df[(df["date"] > train_end_date) & (df["date"] <= val_end_date)].copy()
    df_test = df[df["date"] > val_end_date].copy()

    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"

    print(f"\n📊 Data Split (temporal 70/15/15):")
    print(f"   Train: {df_train['date'].min().strftime('%Y-%m')} — {df_train['date'].max().strftime('%Y-%m')} ({len(df_train):,} records)")
    print(f"   Val:   {df_val['date'].min().strftime('%Y-%m')} — {df_val['date'].max().strftime('%Y-%m')} ({len(df_val):,} records)")
    print(f"   Test:  {df_test['date'].min().strftime('%Y-%m')} — {df_test['date'].max().strftime('%Y-%m')} ({len(df_test):,} records)")

    return {
        "train": df_train,
        "val": df_val,
        "test": df_test,
        "full": pd.concat([df_train, df_val, df_test], ignore_index=True),
    }


def apply_minmax_scaling(splits: dict) -> tuple:
    """
    Normalisasi Min-Max Scaling [0, 1] sesuai Metodologi Laporan Bab III & IV.
    Scaler di-fit HANYA pada train set agar tidak terjadi data leakage.
    """
    feature_cols = [
        "volume_ton", "value_usd", "price_per_kg", "global_coffee_price",
        "usd_idr_rate", "production",
        "volume_rolling_3m", "volume_rolling_6m", "volume_rolling_12m",
        "volume_lag_1", "volume_lag_3", "volume_lag_6", "volume_lag_12",
        "yoy_growth", "mom_growth", "volume_log", "price_ratio",
        "volume_share", "seasonal_strength",
    ]
    cols_to_scale = [c for c in feature_cols if c in splits["train"].columns]

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(splits["train"][cols_to_scale])

    df_norm = splits["full"].copy()
    df_norm[cols_to_scale] = scaler.transform(df_norm[cols_to_scale])

    # Simpan scaler & dataset ternormalisasi
    with open(config.MINMAX_SCALER_PATH, "wb") as f:
        pickle.dump({"scaler": scaler, "columns": cols_to_scale}, f)

    df_norm.to_csv(config.NORMALIZED_DATA_FILE, index=False)

    print(f"\n📏 Min-Max Scaling [0, 1] applied ({len(cols_to_scale)} kolom, fit pada train):")
    print(f"   Scaler saved: {config.MINMAX_SCALER_PATH}")
    print(f"   Normalized data saved: {config.NORMALIZED_DATA_FILE}")
    return df_norm, scaler


def run_preprocessing() -> dict:
    """
    Jalankan seluruh preprocessing pipeline.

    Returns:
        dict: {"train": df, "val": df, "test": df, "full": df, "normalized": df, "scaler": MinMaxScaler}
    """
    print("🔄 Starting preprocessing pipeline...\n")

    # 1. Load data + hapus duplikat
    df = load_raw_data()

    # 2. Handle missing values (interpolasi linier)
    df = handle_missing_values(df)

    # 3. Handle outliers (fit pada train)
    df = remove_outliers_iqr(df, column="volume_ton")

    # 4. Feature engineering
    df = add_time_index(df)
    df = add_rolling_features(df)
    df = add_lag_features(df)
    df = add_growth_rate(df)
    df = add_derived_features(df)

    # 5. Urutkan kembali kronologis per tanggal untuk konsistensi
    df = df.sort_values(["date", "country", "coffee_type"]).reset_index(drop=True)

    # 6. Split data
    splits = split_data(df)

    # 7. Save processed data (skala asli untuk visualisasi USD/ton & evaluasi)
    output_path = config.PROCESSED_DATA_FILE
    splits["full"].to_csv(output_path, index=False)
    print(f"\n✅ Processed data saved: {output_path}")
    print(f"   Total features: {len(splits['full'].columns)}")
    print(f"   Columns: {list(splits['full'].columns)}")

    # 8. Min-Max Scaling [0, 1] sesuai laporan
    df_norm, scaler = apply_minmax_scaling(splits)
    splits["normalized"] = df_norm
    splits["scaler"] = scaler

    return splits


if __name__ == "__main__":
    splits = run_preprocessing()

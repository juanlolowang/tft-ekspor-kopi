"""
Preprocessing Pipeline — Feature Engineering & Data Splitting
================================================================
Membersihkan data, menambah fitur, dan membagi data train/val/test.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_raw_data() -> pd.DataFrame:
    """Load dataset mentah dari CSV."""
    df = pd.read_csv(config.RAW_DATA_FILE, parse_dates=["date"])
    
    # Sesuai Metodologi Laporan: Mengganti koma dengan titik desimal
    for col in df.columns:
        if df[col].dtype == object and col not in ["country", "coffee_type", "date", "group_id", "split"]:
            try:
                df[col] = df[col].str.replace(',', '.').astype(float)
            except (ValueError, AttributeError):
                pass
                
    print(f"📂 Data loaded: {df.shape}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values — forward fill per group lalu interpolasi."""
    df = df.copy()
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    # Forward fill per country-coffee_type group
    df[numeric_cols] = df.groupby(["country", "coffee_type"])[numeric_cols].transform(
        lambda x: x.ffill().bfill()
    )
    
    # Interpolasi sisa NaN
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear")
    
    # Final: fill dengan 0 jika masih ada
    df = df.fillna(0)
    
    print(f"   Missing values handled. Remaining NaN: {df.isna().sum().sum()}")
    return df


def remove_outliers_iqr(df: pd.DataFrame, column: str = "volume_kg", factor: float = 3.0) -> pd.DataFrame:
    """
    Deteksi & cap outlier menggunakan IQR method per group.
    Menggunakan capping alih-alih removal untuk menjaga kontinuitas time series.
    """
    df = df.copy()
    
    # Hitung lower/upper bound per group menggunakan transform
    Q1 = df.groupby(["country", "coffee_type"])[column].transform(lambda x: x.quantile(0.25))
    Q3 = df.groupby(["country", "coffee_type"])[column].transform(lambda x: x.quantile(0.75))
    IQR = Q3 - Q1
    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR
    
    df[column] = df[column].clip(lower=lower, upper=upper)
    
    print(f"   Outlier capping applied (IQR factor={factor})")
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah rolling average features per group."""
    df = df.copy()
    
    for window in config.ROLLING_WINDOWS:
        col_name = f"volume_rolling_{window}m"
        df[col_name] = df.groupby(["country", "coffee_type"])["volume_kg"].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean()
        )
    
    print(f"   Rolling features added: {config.ROLLING_WINDOWS}")
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah lag features per group."""
    df = df.copy()
    
    for lag in config.LAG_PERIODS:
        col_name = f"volume_lag_{lag}"
        df[col_name] = df.groupby(["country", "coffee_type"])["volume_kg"].transform(
            lambda x: x.shift(lag)
        )
    
    # Fill NaN dari lag dengan volume asli (awal series)
    for lag in config.LAG_PERIODS:
        col_name = f"volume_lag_{lag}"
        df[col_name] = df[col_name].fillna(df["volume_kg"])
    
    print(f"   Lag features added: {config.LAG_PERIODS}")
    return df


def add_growth_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah Year-over-Year growth rate."""
    df = df.copy()
    
    df["yoy_growth"] = df.groupby(["country", "coffee_type"])["volume_kg"].transform(
        lambda x: x.pct_change(periods=12)
    )
    df["yoy_growth"] = df["yoy_growth"].fillna(0).clip(-1, 5)  # Cap extreme values
    
    # Month-over-Month growth
    df["mom_growth"] = df.groupby(["country", "coffee_type"])["volume_kg"].transform(
        lambda x: x.pct_change(periods=1)
    )
    df["mom_growth"] = df["mom_growth"].fillna(0).clip(-1, 5)
    
    print("   Growth rate features added (YoY, MoM)")
    return df


def add_time_index(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tambah time_idx (integer index terurut) yang dibutuhkan oleh pytorch-forecasting.
    """
    df = df.copy()
    
    # Time index: integer berurutan dari 0
    unique_dates = df["date"].sort_values().unique()
    date_to_idx = {d: i for i, d in enumerate(unique_dates)}
    df["time_idx"] = df["date"].map(date_to_idx)
    
    # Group ID (untuk pytorch-forecasting)
    df["group_id"] = df["country"] + "__" + df["coffee_type"]
    
    print(f"   Time index added: 0 — {df['time_idx'].max()}")
    return df


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tambah fitur turunan tambahan."""
    df = df.copy()
    
    # Log volume (untuk stabilkan variansi)
    df["volume_log"] = np.log1p(df["volume_kg"])
    
    # Value per kg ratio terhadap global price
    df["price_ratio"] = df["price_per_kg"] / df["global_coffee_price"].clip(lower=0.5)
    
    # Volume share per negara (kontribusi terhadap total bulanan)
    monthly_total = df.groupby("date")["volume_kg"].transform("sum")
    df["volume_share"] = df["volume_kg"] / monthly_total.clip(lower=1)
    
    # Seasonal strength indicator
    monthly_avg = df.groupby(["country", "coffee_type", "month"])["volume_kg"].transform("mean")
    overall_avg = df.groupby(["country", "coffee_type"])["volume_kg"].transform("mean")
    df["seasonal_strength"] = (monthly_avg / overall_avg.clip(lower=1)) - 1
    
    print("   Derived features added (log, price_ratio, volume_share, seasonal_strength)")
    return df


def split_data(df: pd.DataFrame) -> dict:
    """
    Split data temporal: train/val/test.
    TIDAK random split — harus kronologis untuk time series.
    """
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
    
    # Label split
    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"
    
    print(f"\n📊 Data Split (temporal):")
    print(f"   Train: {df_train['date'].min().strftime('%Y-%m')} — {df_train['date'].max().strftime('%Y-%m')} ({len(df_train):,} records)")
    print(f"   Val:   {df_val['date'].min().strftime('%Y-%m')} — {df_val['date'].max().strftime('%Y-%m')} ({len(df_val):,} records)")
    print(f"   Test:  {df_test['date'].min().strftime('%Y-%m')} — {df_test['date'].max().strftime('%Y-%m')} ({len(df_test):,} records)")
    
    return {
        "train": df_train,
        "val": df_val,
        "test": df_test,
        "full": pd.concat([df_train, df_val, df_test], ignore_index=True)
    }


def run_preprocessing() -> dict:
    """
    Jalankan seluruh preprocessing pipeline.
    
    Returns:
        dict: {"train": df, "val": df, "test": df, "full": df}
    """
    print("🔄 Starting preprocessing pipeline...\n")
    
    # 1. Load data
    df = load_raw_data()
    
    # 2. Handle missing values
    df = handle_missing_values(df)
    
    # 3. Handle outliers
    df = remove_outliers_iqr(df)
    
    # 4. Feature engineering
    df = add_time_index(df)
    df = add_rolling_features(df)
    df = add_lag_features(df)
    df = add_growth_rate(df)
    df = add_derived_features(df)
    
    # 5. Split data
    splits = split_data(df)
    
    # 6. Save processed data
    output_path = config.PROCESSED_DATA_FILE
    splits["full"].to_csv(output_path, index=False)
    print(f"\n✅ Processed data saved: {output_path}")
    print(f"   Total features: {len(splits['full'].columns)}")
    print(f"   Columns: {list(splits['full'].columns)}")
    
    return splits


if __name__ == "__main__":
    splits = run_preprocessing()

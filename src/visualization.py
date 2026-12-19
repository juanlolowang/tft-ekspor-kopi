"""
Visualization Utilities — Plotting untuk EDA & Laporan
========================================================
Seluruh satuan telah diselaraskan dengan Laporan Penelitian:
- Volume dalam ton / ribu ton
- Nilai FOB dalam USD / juta USD
- Periode 2014–2024
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Style global
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#f8f9fa",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
})


def plot_total_trend(df: pd.DataFrame, save_path: Path = None):
    """Plot tren total ekspor kopi Indonesia."""
    monthly = df.groupby("date").agg(
        volume=("volume_ton", "sum"),
        value=("value_usd", "sum"),
    ).reset_index()

    start_yr = df["date"].min().year
    end_yr = df["date"].max().year

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    ax1.fill_between(monthly["date"], monthly["volume"] / 1e3, alpha=0.25, color="#2196F3")
    ax1.plot(monthly["date"], monthly["volume"] / 1e3, color="#2196F3", lw=2)
    ax1.set_ylabel("Volume (ribu ton)")
    ax1.set_title(f"Tren Volume Ekspor Kopi Indonesia ({start_yr}–{end_yr})", fontweight="bold", fontsize=14)

    ax2.fill_between(monthly["date"], monthly["value"] / 1e6, alpha=0.25, color="#4CAF50")
    ax2.plot(monthly["date"], monthly["value"] / 1e6, color="#4CAF50", lw=2)
    ax2.set_ylabel("Nilai FOB (juta USD)")
    ax2.set_xlabel("Tahun")
    ax2.set_title(f"Tren Nilai Ekspor Kopi Indonesia ({start_yr}–{end_yr})", fontweight="bold", fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_top_countries(df: pd.DataFrame, top_n: int = 10, save_path: Path = None):
    """Bar chart top negara tujuan (dalam ribu ton)."""
    country_vol = df.groupby("country")["volume_ton"].sum().sort_values(ascending=True).tail(top_n) / 1e3
    start_yr = df["date"].min().year
    end_yr = df["date"].max().year
    max_val = float(country_vol.max())

    fig, ax = plt.subplots(figsize=(10.5, 7))
    colors = plt.cm.viridis(np.linspace(0.2, 0.85, top_n))
    bars = ax.barh(country_vol.index, country_vol.values, color=colors)
    ax.set_xlabel("Total Volume (ribu ton)", fontsize=12)
    ax.set_title(f"Top {top_n} Negara Tujuan Ekspor Kopi Indonesia\n({start_yr}–{end_yr})",
                 fontweight="bold", fontsize=14)
    for bar, val in zip(bars, country_vol.values):
        ax.text(bar.get_width() + max_val * 0.015, bar.get_y() + bar.get_height() / 2,
                f"{val:,.1f}k ton", va="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(0, max_val * 1.18)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_seasonal_pattern(df: pd.DataFrame, save_path: Path = None):
    """Boxplot pola musiman."""
    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_agg = df.groupby(["date", "month"])["volume_ton"].sum().reset_index()
    sns.boxplot(data=monthly_agg, x="month", y="volume_ton", ax=ax, palette="coolwarm")
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Volume Total (ton)")
    ax.set_title("Pola Musiman Ekspor Kopi Indonesia", fontweight="bold", fontsize=14)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
    ax.set_xticklabels(month_labels)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_coffee_type_comparison(df: pd.DataFrame, save_path: Path = None):
    """Perbandingan Robusta vs Arabica."""
    type_monthly = df.groupby(["date", "coffee_type"])["volume_ton"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(14, 6))
    for ct, color in [("Robusta", "#8B4513"), ("Arabica", "#D4A574")]:
        data = type_monthly[type_monthly["coffee_type"] == ct]
        ax.plot(data["date"], data["volume_ton"] / 1e3, label=ct, lw=2, color=color)
        ax.fill_between(data["date"], data["volume_ton"] / 1e3, alpha=0.2, color=color)

    ax.set_xlabel("Tahun")
    ax.set_ylabel("Volume (ribu ton)")
    ax.set_title("Perbandingan Ekspor Robusta vs Arabica", fontweight="bold", fontsize=14)
    ax.legend(fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Path = None):
    """Heatmap korelasi fitur numerik."""
    numeric_cols = [
        "volume_ton", "value_usd", "price_per_kg", "global_coffee_price",
        "usd_idr_rate", "production", "volume_rolling_3m", "volume_rolling_6m",
        "yoy_growth", "volume_share",
    ]
    cols = [c for c in numeric_cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title("Korelasi Antar Fitur", fontweight="bold", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_country_trends(df: pd.DataFrame, countries=None, save_path: Path = None):
    """Plot tren per negara."""
    if countries is None:
        top = df.groupby("country")["volume_ton"].sum().sort_values(ascending=False).head(6)
        countries = top.index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, country in zip(axes.ravel(), countries):
        c_data = df[df["country"] == country].groupby("date")["volume_ton"].sum().reset_index()
        ax.plot(c_data["date"], c_data["volume_ton"] / 1e3, lw=2, color="#1565C0")
        ax.fill_between(c_data["date"], c_data["volume_ton"] / 1e3, alpha=0.2, color="#1565C0")
        ax.set_title(country, fontweight="bold", fontsize=12)
        ax.set_ylabel("Volume (ribu ton)")
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle("Tren Ekspor per Negara Tujuan Utama", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_eda_plots(df: pd.DataFrame, output_dir=None):
    """Generate semua plot EDA."""
    if output_dir is None:
        output_dir = config.RESULTS_DIR / "plots"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("📊 Generating EDA plots...")
    plot_total_trend(df, output_dir / "total_trend.png")
    plot_top_countries(df, save_path=output_dir / "top_countries.png")
    plot_seasonal_pattern(df, save_path=output_dir / "seasonal_pattern.png")
    plot_coffee_type_comparison(df, save_path=output_dir / "coffee_type_comparison.png")
    plot_country_trends(df, save_path=output_dir / "country_trends.png")
    if "volume_rolling_3m" in df.columns:
        plot_correlation_heatmap(df, save_path=output_dir / "correlation_heatmap.png")
    print(f"✅ All EDA plots saved to {output_dir}")


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    generate_all_eda_plots(df)

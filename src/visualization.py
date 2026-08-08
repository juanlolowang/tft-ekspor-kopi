"""
Visualization Utilities — Plotting untuk EDA & Laporan
========================================================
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


def plot_total_trend(df, save_path=None):
    """Plot tren total ekspor kopi Indonesia."""
    monthly = df.groupby("date").agg(
        volume=("volume_kg", "sum"), value=("value_usd", "sum")
    ).reset_index()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    ax1.fill_between(monthly["date"], monthly["volume"] / 1e6, alpha=0.3, color="#2196F3")
    ax1.plot(monthly["date"], monthly["volume"] / 1e6, color="#2196F3", lw=2)
    ax1.set_ylabel("Volume (juta kg)")
    ax1.set_title("Tren Volume Ekspor Kopi Indonesia", fontweight="bold", fontsize=14)

    ax2.fill_between(monthly["date"], monthly["value"] / 1e6, alpha=0.3, color="#4CAF50")
    ax2.plot(monthly["date"], monthly["value"] / 1e6, color="#4CAF50", lw=2)
    ax2.set_ylabel("Nilai (juta USD)")
    ax2.set_xlabel("Tahun")
    ax2.set_title("Tren Nilai Ekspor Kopi Indonesia", fontweight="bold", fontsize=14)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_top_countries(df, top_n=10, save_path=None):
    """Bar chart top negara tujuan."""
    country_vol = df.groupby("country")["volume_kg"].sum().sort_values(ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, top_n))
    bars = ax.barh(country_vol.index, country_vol.values / 1e9, color=colors)
    ax.set_xlabel("Total Volume (miliar kg)")
    ax.set_title(f"Top {top_n} Negara Tujuan Ekspor Kopi Indonesia\n(2010–2025)", fontweight="bold", fontsize=14)
    for bar, val in zip(bars, country_vol.values / 1e9):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.2f}B", va="center", fontsize=10, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_seasonal_pattern(df, save_path=None):
    """Boxplot pola musiman."""
    fig, ax = plt.subplots(figsize=(12, 6))
    monthly_agg = df.groupby(["date", "month"])["volume_kg"].sum().reset_index()
    sns.boxplot(data=monthly_agg, x="month", y="volume_kg", ax=ax, palette="coolwarm")
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Volume Total (kg)")
    ax.set_title("Pola Musiman Ekspor Kopi Indonesia", fontweight="bold", fontsize=14)
    month_labels = ["Jan","Feb","Mar","Apr","Mei","Jun","Jul","Agu","Sep","Okt","Nov","Des"]
    ax.set_xticklabels(month_labels)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_coffee_type_comparison(df, save_path=None):
    """Perbandingan Robusta vs Arabica."""
    type_monthly = df.groupby(["date", "coffee_type"])["volume_kg"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(14, 6))
    for ct, color in [("Robusta", "#8B4513"), ("Arabica", "#D4A574")]:
        data = type_monthly[type_monthly["coffee_type"] == ct]
        ax.plot(data["date"], data["volume_kg"] / 1e6, label=ct, lw=2, color=color)
        ax.fill_between(data["date"], data["volume_kg"] / 1e6, alpha=0.2, color=color)

    ax.set_xlabel("Tahun")
    ax.set_ylabel("Volume (juta kg)")
    ax.set_title("Perbandingan Ekspor Robusta vs Arabica", fontweight="bold", fontsize=14)
    ax.legend(fontsize=12)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_correlation_heatmap(df, save_path=None):
    """Heatmap korelasi fitur numerik."""
    numeric_cols = ["volume_kg", "value_usd", "price_per_kg", "global_coffee_price",
                    "usd_idr_rate", "volume_rolling_3m", "volume_rolling_6m",
                    "yoy_growth", "volume_share"]
    cols = [c for c in numeric_cols if c in df.columns]
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title("Korelasi Antar Fitur", fontweight="bold", fontsize=14)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_country_trends(df, countries=None, save_path=None):
    """Plot tren per negara."""
    if countries is None:
        top = df.groupby("country")["volume_kg"].sum().sort_values(ascending=False).head(6)
        countries = top.index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    for ax, country in zip(axes.ravel(), countries):
        c_data = df[df["country"] == country].groupby("date")["volume_kg"].sum().reset_index()
        ax.plot(c_data["date"], c_data["volume_kg"] / 1e6, lw=2, color="#1565C0")
        ax.fill_between(c_data["date"], c_data["volume_kg"] / 1e6, alpha=0.2, color="#1565C0")
        ax.set_title(country, fontweight="bold", fontsize=12)
        ax.set_ylabel("Volume (juta kg)")
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle("Tren Ekspor per Negara Tujuan", fontsize=15, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def generate_all_eda_plots(df, output_dir=None):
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

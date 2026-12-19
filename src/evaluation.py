"""
Evaluation — Metrik Evaluasi & Perbandingan Model
===================================================
Sesuai Laporan Penelitian (Rumusan Masalah, Tujuan, Bab II, Tabel 4.2, Kesimpulan):
Menggunakan tepat 3 metrik utama: MAE, RMSE, dan R² (Coefficient of Determination).
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def calculate_metrics(actual, predicted) -> dict:
    """Hitung 3 metrik evaluasi utama sesuai laporan: MAE, RMSE, dan R²."""
    actual = np.asarray(actual, dtype=float).flatten()
    predicted = np.asarray(predicted, dtype=float).flatten()
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted) if len(actual) > 1 else np.nan

    return {
        "MAE": round(float(mae), 2),
        "RMSE": round(float(rmse), 2),
        "R2": round(float(r2), 4),
    }


def _verify_alignment(tft_df: pd.DataFrame, baseline_results: pd.DataFrame):
    """Pastikan ketiga model dievaluasi pada himpunan (group_id, date) yang identik."""
    if tft_df is None or "date" not in tft_df.columns or "date" not in baseline_results.columns:
        return
    tft_keys = set(zip(tft_df["group_id"], tft_df["date"]))
    for m_name in baseline_results["model"].unique():
        m_sub = baseline_results[baseline_results["model"] == m_name]
        m_keys = set(zip(m_sub["group_id"], m_sub["date"]))
        if tft_keys != m_keys:
            print(f"   ⚠️  Alignment warning: TFT={len(tft_keys)} vs {m_name}={len(m_keys)}")
        else:
            print(f"   ✅ Alignment verified: TFT & {m_name} evaluasi identik ({len(tft_keys)} baris)")


def compare_models(tft_results, baseline_results: pd.DataFrame) -> pd.DataFrame:
    """
    Bandingkan TFT vs baseline models (SARIMA & LSTM) pada test set yang sama.

    Args:
        tft_results: pd.DataFrame (dari tft_predictions.csv) atau dict {"predictions", "actuals"}
        baseline_results: pd.DataFrame dengan kolom [model, actual, predicted]
    """
    print("=" * 60 + "\n🏆 MODEL COMPARISON (MAE, RMSE, R²)\n" + "=" * 60)

    comparison = []

    if isinstance(tft_results, pd.DataFrame):
        tft_df = tft_results
        _verify_alignment(tft_df, baseline_results)
        tft_metrics = calculate_metrics(tft_df["actual"].values, tft_df["predicted"].values)
    else:
        tft_metrics = calculate_metrics(tft_results["actuals"], tft_results["predictions"])

    tft_metrics["Model"] = "TFT"
    comparison.append(tft_metrics)
    print(f"\n   TFT   : MAE={tft_metrics['MAE']:>12,.2f}  RMSE={tft_metrics['RMSE']:>12,.2f}  R²={tft_metrics['R2']:.4f}")

    for model_name in baseline_results["model"].unique():
        m_data = baseline_results[baseline_results["model"] == model_name]
        metrics = calculate_metrics(m_data["actual"].values, m_data["predicted"].values)
        metrics["Model"] = model_name
        comparison.append(metrics)
        print(f"   {model_name:6s}: MAE={metrics['MAE']:>12,.2f}  RMSE={metrics['RMSE']:>12,.2f}  R²={metrics['R2']:.4f}")

    comparison_df = pd.DataFrame(comparison)[["Model", "MAE", "RMSE", "R2"]]
    comparison_df.to_csv(config.EVALUATION_RESULTS_FILE, index=False)
    print(f"\n✅ Comparison saved: {config.EVALUATION_RESULTS_FILE}")
    return comparison_df


def plot_comparison(comparison_df: pd.DataFrame, save_path: Path = None):
    """Bar chart perbandingan 3 metrik utama sesuai laporan: MAE, RMSE, dan R²."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    metrics = [("MAE", "MAE (USD, lebih rendah lebih baik)"),
               ("RMSE", "RMSE (USD, lebih rendah lebih baik)"),
               ("R2", "R² (lebih tinggi lebih baik)")]
    colors = {"TFT": "#2196F3", "SARIMA": "#FF9800", "LSTM": "#4CAF50"}

    for ax, (metric, title) in zip(axes, metrics):
        vals = comparison_df[metric].values
        bars = ax.bar(
            comparison_df["Model"],
            vals,
            color=[colors.get(m, "#9E9E9E") for m in comparison_df["Model"]],
            width=0.55,
        )
        ax.set_title(title, fontsize=12.5, fontweight="bold")
        ax.set_ylabel(metric, fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        max_v = max(float(np.max(vals)), 1e-6)
        ax.set_ylim(0, max_v * 1.18)
        for bar, val in zip(bars, vals):
            label = f"{val:.4f}" if metric == "R2" else f"{val:,.0f}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max_v * 0.02,
                    label, ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.suptitle("Perbandingan Model — TFT vs SARIMA vs LSTM (Test Set Mei–Okt 2023)",
                 fontsize=14.5, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def plot_per_horizon(baseline_results: pd.DataFrame, save_path: Path = None):
    """Plot metrik MAE & RMSE per forecast horizon."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for model_name in baseline_results["model"].unique():
        m_data = baseline_results[baseline_results["model"] == model_name]
        horizon_metrics = []
        for h in sorted(m_data["horizon"].unique()):
            h_data = m_data[m_data["horizon"] == h]
            mae = mean_absolute_error(h_data["actual"], h_data["predicted"])
            rmse = np.sqrt(mean_squared_error(h_data["actual"], h_data["predicted"]))
            horizon_metrics.append({"horizon": h, "MAE": mae, "RMSE": rmse})
        hdf = pd.DataFrame(horizon_metrics)
        axes[0].plot(hdf["horizon"], hdf["MAE"], "o-", label=model_name, lw=2)
        axes[1].plot(hdf["horizon"], hdf["RMSE"], "o-", label=model_name, lw=2)

    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.set_xlabel("Forecast Horizon (bulan)")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} per Horizon", fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    print("Run evaluation via run_pipeline.py")

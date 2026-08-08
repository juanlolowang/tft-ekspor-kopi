"""
Evaluation — Metrik Evaluasi & Perbandingan Model
===================================================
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
import seaborn as sns


def calculate_metrics(actual, predicted):
    """Hitung semua metrik evaluasi."""
    actual = np.array(actual).flatten()
    predicted = np.array(predicted).flatten()
    mask = ~(np.isnan(actual) | np.isnan(predicted))
    actual, predicted = actual[mask], predicted[mask]
    if len(actual) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    nonzero = actual != 0
    mape = np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100 if nonzero.sum() > 0 else np.nan
    r2 = r2_score(actual, predicted) if len(actual) > 1 else np.nan

    return {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE": round(mape, 2), "R2": round(r2, 4)}


def compare_models(tft_results, baseline_results):
    """
    Bandingkan TFT vs baseline models.

    Args:
        tft_results: dict {"predictions": np.array, "actuals": np.array}
        baseline_results: pd.DataFrame dengan kolom [model, actual, predicted]
    """
    print("=" * 60 + "\n🏆 MODEL COMPARISON\n" + "=" * 60)

    comparison = []

    # TFT metrics
    tft_metrics = calculate_metrics(tft_results["actuals"], tft_results["predictions"])
    tft_metrics["Model"] = "TFT"
    comparison.append(tft_metrics)
    print(f"\n   TFT:    MAE={tft_metrics['MAE']:>10.2f}  RMSE={tft_metrics['RMSE']:>10.2f}  MAPE={tft_metrics['MAPE']:>6.2f}%  R²={tft_metrics['R2']:.4f}")

    # Baseline metrics
    for model_name in baseline_results["model"].unique():
        m_data = baseline_results[baseline_results["model"] == model_name]
        metrics = calculate_metrics(m_data["actual"].values, m_data["predicted"].values)
        metrics["Model"] = model_name
        comparison.append(metrics)
        print(f"   {model_name:6s}: MAE={metrics['MAE']:>10.2f}  RMSE={metrics['RMSE']:>10.2f}  MAPE={metrics['MAPE']:>6.2f}%  R²={metrics['R2']:.4f}")

    comparison_df = pd.DataFrame(comparison)
    comparison_df = comparison_df[["Model", "MAE", "RMSE", "MAPE", "R2"]]
    comparison_df.to_csv(config.EVALUATION_RESULTS_FILE, index=False)
    print(f"\n✅ Comparison saved: {config.EVALUATION_RESULTS_FILE}")
    return comparison_df


def plot_comparison(comparison_df, save_path=None):
    """Bar chart perbandingan model."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    metrics = ["MAE", "RMSE", "MAPE", "R2"]
    colors = {"TFT": "#2196F3", "SARIMA": "#FF9800", "LSTM": "#4CAF50"}

    for ax, metric in zip(axes, metrics):
        bars = ax.bar(comparison_df["Model"], comparison_df[metric],
                      color=[colors.get(m, "#9E9E9E") for m in comparison_df["Model"]])
        ax.set_title(metric, fontsize=14, fontweight="bold")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, val in zip(bars, comparison_df[metric]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    plt.suptitle("Perbandingan Model — TFT vs Baseline", fontsize=16, fontweight="bold")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_horizon(baseline_results, save_path=None):
    """Plot metrik per forecast horizon."""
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

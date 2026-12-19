"""
Pipeline Runner — Eksekusi End-to-End
=======================================
Menjalankan seluruh tahapan: data generation → preprocessing → clustering → TFT → baselines → evaluation.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

from src.data_adapter import run_data_adapter
from src.data_generator import generate_dataset, save_raw_data
from src.preprocessing import run_preprocessing
from src.clustering import run_full_clustering
from src.visualization import generate_all_eda_plots
from src.evaluation import calculate_metrics, compare_models, plot_comparison


def run_pipeline(skip_tft=False, skip_baselines=False):
    """
    Jalankan seluruh pipeline.
    
    Args:
        skip_tft: Skip TFT training (untuk testing cepat)
        skip_baselines: Skip baseline models
    """
    start_time = time.time()
    
    print("╔" + "═" * 58 + "╗")
    print("║  PIPELINE: TFT Ekspor Kopi Indonesia                     ║")
    print("║  Clustering & Prediksi Tren                              ║")
    print("╚" + "═" * 58 + "╝\n")
    
    # ─── Step 1: Load & Adapt Data Real ──────────────────────
    print("\n" + "─" * 60)
    print("📦 STEP 1: Adaptasi Data Real (Tahunan → Bulanan)")
    print("─" * 60)
    real_data_path = config.RAW_DIR / "Dataset Ekspor Kopi.csv"
    if real_data_path.exists():
        df_raw = run_data_adapter()
    else:
        print("⚠️  Dataset real tidak ditemukan, generate data sintetis...")
        df_raw = generate_dataset()
        save_raw_data(df_raw)
    
    # ─── Step 2: Preprocessing ───────────────────────────────
    print("\n" + "─" * 60)
    print("🔧 STEP 2: Preprocessing & Feature Engineering")
    print("─" * 60)
    splits = run_preprocessing()
    df_full = splits["full"]
    
    # ─── Step 3: EDA Plots ───────────────────────────────────
    print("\n" + "─" * 60)
    print("📊 STEP 3: Exploratory Data Analysis")
    print("─" * 60)
    generate_all_eda_plots(df_full)
    
    # ─── Step 4: Clustering ──────────────────────────────────
    print("\n" + "─" * 60)
    print("🎯 STEP 4: Clustering (DTW + K-Means)")
    print("─" * 60)
    cluster_results = run_full_clustering(df_full)
    cluster_map = dict(zip(cluster_results["country_names"],
                           cluster_results["labels"].tolist()))
    
    # ─── Step 5: TFT Model ──────────────────────────────────
    tft_results = None
    if not skip_tft:
        print("\n" + "─" * 60)
        print("🧠 STEP 5: Temporal Fusion Transformer")
        print("─" * 60)
        from src.tft_model import run_tft_pipeline
        tft_results = run_tft_pipeline(df_full, cluster_map)
    else:
        print("\n⏭️  STEP 5: TFT SKIPPED")
    
    # ─── Step 6: Baseline Models ─────────────────────────────
    baseline_results = None
    if not skip_baselines:
        print("\n" + "─" * 60)
        print("📉 STEP 6: Baseline Models (SARIMA + LSTM)")
        print("─" * 60)
        from src.baseline_models import run_arima_pipeline, run_lstm_pipeline
        import pandas as pd
        
        arima_results = run_arima_pipeline(df_full, forecast_horizon=config.TFT_MAX_PREDICTION_LENGTH)
        lstm_results = run_lstm_pipeline(df_full, horizon=config.TFT_MAX_PREDICTION_LENGTH)
        baseline_results = pd.concat([arima_results, lstm_results], ignore_index=True)
        baseline_results.to_csv(config.RESULTS_DIR / "baseline_results.csv", index=False)
    else:
        print("\n⏭️  STEP 6: Baselines SKIPPED")
    
    # ─── Step 7: Evaluation ──────────────────────────────────
    if tft_results and baseline_results is not None:
        print("\n" + "─" * 60)
        print("🏆 STEP 7: Evaluation & Comparison (MAE, RMSE, R²)")
        print("─" * 60)
        comparison = compare_models(tft_results["predictions_df"], baseline_results)
        plot_dir = config.RESULTS_DIR / "plots"
        plot_comparison(comparison, save_path=plot_dir / "model_comparison.png")
    
    # ─── Summary ─────────────────────────────────────────────
    elapsed = time.time() - start_time
    print("\n" + "═" * 60)
    print(f"✅ PIPELINE COMPLETE — {elapsed:.1f} detik")
    print("═" * 60)
    print(f"\n📁 Output directory: {config.RESULTS_DIR}")
    print(f"📊 Plots: {config.RESULTS_DIR / 'plots'}")
    print(f"\n🚀 Jalankan dashboard: streamlit run app.py")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="TFT Ekspor Kopi Pipeline")
    parser.add_argument("--skip-tft", action="store_true", help="Skip TFT training")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip baseline models")
    parser.add_argument("--quick", action="store_true", help="Quick run (skip TFT & baselines)")
    args = parser.parse_args()
    
    if args.quick:
        args.skip_tft = True
        args.skip_baselines = True
    
    run_pipeline(skip_tft=args.skip_tft, skip_baselines=args.skip_baselines)

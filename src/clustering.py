"""
Clustering — DTW + K-Means untuk Negara Tujuan Ekspor
=======================================================
Mengelompokkan negara berdasarkan pola time series volume ekspor.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
import warnings
import pickle

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def prepare_clustering_data(df: pd.DataFrame) -> tuple:
    """
    Siapkan data untuk clustering: agregasi per negara per bulan.
    
    Returns:
        (time_series_array, country_names, dates)
    """
    # Agregasi: total nilai per negara per bulan (gabung Robusta + Arabica)
    agg = df.groupby(["date", "country"])["value_usd"].sum().reset_index()
    
    # Pivot: negara x bulan
    pivot = agg.pivot(index="country", columns="date", values="value_usd").fillna(0)
    
    country_names = pivot.index.tolist()
    dates = pivot.columns.tolist()
    
    # Convert ke 3D array untuk tslearn: (n_series, n_timesteps, n_features)
    ts_array = pivot.values.reshape(len(country_names), -1, 1)
    
    print(f"📊 Clustering data prepared:")
    print(f"   Series: {len(country_names)} negara")
    print(f"   Timesteps: {ts_array.shape[1]} bulan")
    
    return ts_array, country_names, dates


def find_optimal_k(ts_scaled: np.ndarray, k_range=None) -> dict:
    """
    Cari K optimal menggunakan Silhouette Score + Inertia (Elbow).
    
    Returns:
        dict: {"silhouette_scores": [...], "inertias": [...], "optimal_k": int}
    """
    if k_range is None:
        k_range = config.CLUSTER_K_RANGE
    
    silhouette_scores = []
    inertias = []
    
    print("\n🔍 Mencari K optimal...")
    
    for k in k_range:
        model = TimeSeriesKMeans(
            n_clusters=k,
            metric=config.DTW_METRIC,
            max_iter=10,
            random_state=config.CLUSTERING_RANDOM_STATE,
            verbose=0
        )
        labels = model.fit_predict(ts_scaled)
        inertia = model.inertia_
        
        # Silhouette score (perlu flatten untuk sklearn)
        ts_flat = ts_scaled.reshape(ts_scaled.shape[0], -1)
        sil_score = silhouette_score(ts_flat, labels, metric="euclidean")
        
        silhouette_scores.append(sil_score)
        inertias.append(inertia)
        
        print(f"   K={k}: Silhouette={sil_score:.4f}, Inertia={inertia:.2f}")
    
    # Optimal K = highest silhouette
    optimal_idx = np.argmax(silhouette_scores)
    optimal_k = list(k_range)[optimal_idx]
    
    print(f"\n✅ Optimal K = {optimal_k} (Silhouette = {silhouette_scores[optimal_idx]:.4f})")
    
    return {
        "k_range": list(k_range),
        "silhouette_scores": silhouette_scores,
        "inertias": inertias,
        "optimal_k": optimal_k
    }


def run_clustering(ts_scaled: np.ndarray, n_clusters: int) -> tuple:
    """
    Jalankan DTW K-Means clustering.
    
    Returns:
        (model, labels)
    """
    print(f"\n🔄 Running DTW K-Means (K={n_clusters})...")
    
    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric=config.DTW_METRIC,
        max_iter=30,
        random_state=config.CLUSTERING_RANDOM_STATE,
        verbose=1
    )
    labels = model.fit_predict(ts_scaled)
    
    print(f"✅ Clustering selesai!")
    
    return model, labels


def plot_elbow_silhouette(results: dict, save_path: Path = None):
    """Plot Elbow Method + Silhouette Score."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    k_range = results["k_range"]
    
    # Elbow plot
    ax1.plot(k_range, results["inertias"], "bo-", linewidth=2, markersize=8)
    ax1.set_xlabel("Jumlah Cluster (K)", fontsize=12)
    ax1.set_ylabel("Inertia", fontsize=12)
    ax1.set_title("Elbow Method", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=results["optimal_k"], color="red", linestyle="--", alpha=0.7, label=f"K optimal = {results['optimal_k']}")
    ax1.legend()
    
    # Silhouette plot
    ax2.plot(k_range, results["silhouette_scores"], "ro-", linewidth=2, markersize=8)
    ax2.set_xlabel("Jumlah Cluster (K)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("Silhouette Score", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=results["optimal_k"], color="blue", linestyle="--", alpha=0.7, label=f"K optimal = {results['optimal_k']}")
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def plot_clusters(ts_scaled: np.ndarray, labels: np.ndarray, model, 
                  country_names: list, save_path: Path = None):
    """Visualisasi cluster — time series per cluster dengan barycenter."""
    n_clusters = len(np.unique(labels))
    
    fig, axes = plt.subplots(1, n_clusters, figsize=(6 * n_clusters, 5), sharey=True)
    if n_clusters == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, n_clusters))
    
    for k in range(n_clusters):
        ax = axes[k]
        members = np.where(labels == k)[0]
        
        for idx in members:
            ax.plot(ts_scaled[idx].ravel(), alpha=0.3, color=colors[k])
        
        # Barycenter
        ax.plot(model.cluster_centers_[k].ravel(), linewidth=3, color="black", 
                linestyle="--", label="Barycenter")
        
        member_names = [country_names[i] for i in members]
        ax.set_title(f"Cluster {k+1}\n({len(members)} negara)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Bulan", fontsize=11)
        if k == 0:
            ax.set_ylabel("Nilai (normalized)", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Annotate member names (limit to top 5 to prevent overflow)
        if len(member_names) > 6:
            text = "\n".join(member_names[:5]) + f"\n...(+{len(member_names)-5} lainnya)"
        else:
            text = "\n".join(member_names)
        
        ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8,
                verticalalignment="top", bbox=dict(boxstyle="round,pad=0.3", 
                facecolor=colors[k], alpha=0.3))
    
    plt.suptitle("Hasil Clustering Negara Tujuan Ekspor Kopi (DTW + K-Means)", 
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def create_cluster_summary(labels: np.ndarray, country_names: list, 
                           df: pd.DataFrame) -> pd.DataFrame:
    """Buat summary tabel cluster assignment."""
    cluster_df = pd.DataFrame({
        "country": country_names,
        "cluster": labels
    })
    
    # Tambah statistik per negara
    stats = df.groupby("country").agg(
        total_volume=("volume_kg", "sum"),
        avg_monthly_volume=("volume_kg", "mean"),
        total_value=("value_usd", "sum"),
        avg_price=("price_per_kg", "mean")
    ).reset_index()
    
    cluster_df = cluster_df.merge(stats, on="country")
    cluster_df = cluster_df.sort_values(["cluster", "total_volume"], ascending=[True, False])
    
    return cluster_df


def run_full_clustering(df: pd.DataFrame) -> dict:
    """
    Jalankan full clustering pipeline.
    
    Returns:
        dict: {
            "model": TimeSeriesKMeans,
            "labels": np.ndarray,
            "country_names": list,
            "optimal_k": int,
            "cluster_summary": pd.DataFrame,
            "k_search_results": dict
        }
    """
    print("=" * 60)
    print("🎯 CLUSTERING PIPELINE")
    print("=" * 60)
    
    # 1. Prepare data
    ts_array, country_names, dates = prepare_clustering_data(df)
    
    # 2. Scale
    scaler = TimeSeriesScalerMeanVariance()
    ts_scaled = scaler.fit_transform(ts_array)
    
    # 3. Find optimal K
    k_results = find_optimal_k(ts_scaled)
    
    # 4. Run clustering with optimal K
    model, labels = run_clustering(ts_scaled, k_results["optimal_k"])
    
    # 5. Plots
    plot_dir = config.RESULTS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    
    plot_elbow_silhouette(k_results, save_path=plot_dir / "elbow_silhouette.png")
    plot_clusters(ts_scaled, labels, model, country_names, 
                  save_path=plot_dir / "cluster_visualization.png")
    
    # 6. Summary
    cluster_summary = create_cluster_summary(labels, country_names, df)
    cluster_summary.to_csv(config.CLUSTERING_RESULTS_FILE, index=False)
    
    print(f"\n📋 Cluster Summary:")
    for k in range(k_results["optimal_k"]):
        members = cluster_summary[cluster_summary["cluster"] == k]
        print(f"\n   Cluster {k+1}:")
        for _, row in members.iterrows():
            print(f"   - {row['country']} (avg {row['avg_monthly_volume']:,.0f} kg/bulan)")
    
    # Save model
    model_path = config.MODEL_DIR / "clustering_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "labels": labels, 
                      "country_names": country_names}, f)
    print(f"\n✅ Model disimpan: {model_path}")
    
    return {
        "model": model,
        "labels": labels,
        "country_names": country_names,
        "optimal_k": k_results["optimal_k"],
        "cluster_summary": cluster_summary,
        "k_search_results": k_results,
        "scaler": scaler,
        "ts_scaled": ts_scaled
    }


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    results = run_full_clustering(df)

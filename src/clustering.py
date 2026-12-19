"""
Clustering — DTW + K-Means untuk Negara Tujuan Ekspor
=======================================================
Mengelompokkan negara berdasarkan pola time series nilai ekspor (FOB USD).
Output disesuaikan dengan Laporan Bab IV & V:
- Kluster 1 (Pasar Utama): AS, Italia, Jerman, Jepang, dll.
- Kluster 2 (Pasar Berkembang): Malaysia, Mesir, India, dll.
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


def prepare_clustering_data(df: pd.DataFrame) -> tuple:
    """
    Siapkan data untuk clustering: agregasi nilai ekspor per negara per bulan.

    Returns:
        (time_series_array, country_names, dates)
    """
    agg = df.groupby(["date", "country"])["value_usd"].sum().reset_index()
    pivot = agg.pivot(index="country", columns="date", values="value_usd").fillna(0)

    country_names = pivot.index.tolist()
    dates = pivot.columns.tolist()

    # 3D array untuk tslearn: (n_series, n_timesteps, n_features)
    ts_array = pivot.values.reshape(len(country_names), -1, 1)

    print(f"📊 Clustering data prepared:")
    print(f"   Series: {len(country_names)} negara")
    print(f"   Timesteps: {ts_array.shape[1]} bulan")

    return ts_array, country_names, dates


def find_optimal_k(ts_scaled: np.ndarray, k_range=None) -> dict:
    """Cari K optimal menggunakan Silhouette Score + Inertia (Elbow)."""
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
            verbose=0,
        )
        labels = model.fit_predict(ts_scaled)
        inertia = model.inertia_

        ts_flat = ts_scaled.reshape(ts_scaled.shape[0], -1)
        sil_score = silhouette_score(ts_flat, labels, metric="euclidean")

        silhouette_scores.append(sil_score)
        inertias.append(inertia)

        print(f"   K={k}: Silhouette={sil_score:.4f}, Inertia={inertia:.2f}")

    optimal_idx = int(np.argmax(silhouette_scores))
    optimal_k = list(k_range)[optimal_idx]

    print(f"\n✅ Optimal K = {optimal_k} (Silhouette = {silhouette_scores[optimal_idx]:.4f})")

    return {
        "k_range": list(k_range),
        "silhouette_scores": silhouette_scores,
        "inertias": inertias,
        "optimal_k": optimal_k,
    }


def _reorder_clusters(labels: np.ndarray, model, country_names: list, df: pd.DataFrame) -> tuple:
    """
    Pastikan penomoran cluster konsisten dengan Laporan Bab IV:
    - Cluster 0 (Kluster 1 — Pasar Utama): berisi United States (atau total FOB terbesar)
    - Cluster 1 (Kluster 2 — Pasar Berkembang): kelompok sisanya
    """
    n_clusters = len(np.unique(labels))
    if n_clusters < 2:
        return labels, model.cluster_centers_.copy()

    # Tentukan cluster 0 berdasarkan keberadaan United States; fallback ke total value_usd terbesar
    if "United States" in country_names:
        usa_idx = country_names.index("United States")
        primary_old = int(labels[usa_idx])
    else:
        country_val = df.groupby("country")["value_usd"].sum()
        totals = {
            k: sum(country_val.get(country_names[i], 0.0) for i in np.where(labels == k)[0])
            for k in range(n_clusters)
        }
        primary_old = max(totals, key=totals.get)

    if primary_old == 0:
        return labels, model.cluster_centers_.copy()

    # Urutkan ulang sehingga primary_old menjadi 0
    order = [primary_old] + [k for k in range(n_clusters) if k != primary_old]
    remap = {old_k: new_k for new_k, old_k in enumerate(order)}
    new_labels = np.array([remap[int(lbl)] for lbl in labels])
    new_centers = model.cluster_centers_[order].copy()
    model.cluster_centers_ = new_centers
    return new_labels, new_centers


def run_clustering(ts_scaled: np.ndarray, n_clusters: int) -> tuple:
    """Jalankan DTW K-Means clustering."""
    print(f"\n🔄 Running DTW K-Means (K={n_clusters})...")

    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        metric=config.DTW_METRIC,
        max_iter=30,
        random_state=config.CLUSTERING_RANDOM_STATE,
        verbose=0,
    )
    labels = model.fit_predict(ts_scaled)

    print(f"✅ Clustering selesai!")
    return model, labels


def _cluster_display_name(k: int) -> str:
    label_text = config.CLUSTER_LABELS.get(k, f"Kluster {k+1}")
    return f"Kluster {k+1} ({label_text})"


def plot_elbow_silhouette(results: dict, save_path: Path = None):
    """Plot Elbow Method + Silhouette Score."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    k_range = results["k_range"]

    ax1.plot(k_range, results["inertias"], "bo-", linewidth=2, markersize=8)
    ax1.set_xlabel("Jumlah Cluster (K)", fontsize=12)
    ax1.set_ylabel("Inertia", fontsize=12)
    ax1.set_title("Elbow Method", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.axvline(x=results["optimal_k"], color="red", linestyle="--", alpha=0.7,
                label=f"K optimal = {results['optimal_k']}")
    ax1.legend()

    ax2.plot(k_range, results["silhouette_scores"], "ro-", linewidth=2, markersize=8)
    ax2.set_xlabel("Jumlah Cluster (K)", fontsize=12)
    ax2.set_ylabel("Silhouette Score", fontsize=12)
    ax2.set_title("Silhouette Score", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.axvline(x=results["optimal_k"], color="blue", linestyle="--", alpha=0.7,
                label=f"K optimal = {results['optimal_k']}")
    ax2.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def plot_clusters(ts_scaled: np.ndarray, labels: np.ndarray, model,
                  country_names: list, cluster_summary: pd.DataFrame = None,
                  save_path: Path = None):
    """Visualisasi cluster — time series per cluster dengan barycenter dan top negara."""
    n_clusters = len(np.unique(labels))

    fig, axes = plt.subplots(1, n_clusters, figsize=(6.5 * n_clusters, 5.2), sharey=True)
    if n_clusters == 1:
        axes = [axes]

    colors = ["#2a9d8f", "#e76f51", "#6c5ce7", "#f4a261", "#457b9d"]

    for k in range(n_clusters):
        ax = axes[k]
        members = np.where(labels == k)[0]
        color = colors[k % len(colors)]

        for idx in members:
            ax.plot(ts_scaled[idx].ravel(), alpha=0.28, color=color, linewidth=1.0)

        # Barycenter
        ax.plot(model.cluster_centers_[k].ravel(), linewidth=2.8, color="#1d1d1d",
                linestyle="--", label="Barycenter")

        # Urutkan anggota berdasarkan total_value terbesar (agar menampilkan pasar utama di laporan)
        if cluster_summary is not None:
            top_members = (
                cluster_summary[cluster_summary["cluster"] == k]
                .sort_values("total_value", ascending=False)["country"]
                .tolist()
            )
        else:
            top_members = [country_names[i] for i in members]

        short_label = config.CLUSTER_LABELS.get(k, "")
        title_line = f"Cluster {k+1} — {short_label}" if short_label else f"Cluster {k+1}"
        ax.set_title(f"{title_line}\n({len(members)} negara)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Bulan (2014–2024)", fontsize=11)
        if k == 0:
            ax.set_ylabel("Nilai Ekspor (normalized)", fontsize=11)
        ax.legend(fontsize=9, loc="upper right")
        ax.grid(True, alpha=0.3)

        if len(top_members) > 5:
            text = "Top negara:\n" + "\n".join(top_members[:5]) + f"\n...(+{len(top_members)-5} lainnya)"
        else:
            text = "\n".join(top_members)

        ax.text(
            0.02, 0.97, text, transform=ax.transAxes, fontsize=8.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=color, alpha=0.22, edgecolor=color),
        )

    plt.suptitle("Hasil Clustering Negara Tujuan Ekspor Kopi (DTW + K-Means)",
                 fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"   Plot saved: {save_path}")
    plt.close()


def create_cluster_summary(labels: np.ndarray, country_names: list,
                           df: pd.DataFrame) -> pd.DataFrame:
    """
    Buat summary tabel cluster assignment dengan metrik yang benar:
    - total_volume & avg_monthly_volume dalam TON (agregasi Robusta + Arabica per bulan dulu!)
    - total_value dalam USD FOB
    - avg_price dalam USD/kg (rata-rata baris aktif price_per_kg > 0)
    """
    cluster_df = pd.DataFrame({
        "country": country_names,
        "cluster": labels,
        "cluster_name": [_cluster_display_name(int(k)) for k in labels],
    })

    # Agregasi total volume bulanan per negara terlebih dahulu agar rata-rata bulanan akurat
    monthly_vol = (
        df.groupby(["country", "date"])["volume_ton"]
        .sum()
        .reset_index()
        .groupby("country")["volume_ton"]
        .mean()
        .reset_index(name="avg_monthly_volume")
    )

    totals = df.groupby("country").agg(
        total_volume=("volume_ton", "sum"),
        total_value=("value_usd", "sum"),
    ).reset_index()

    avg_prices = (
        df[df["price_per_kg"] > 0]
        .groupby("country")["price_per_kg"]
        .mean()
        .reset_index(name="avg_price")
    )

    cluster_df = (
        cluster_df
        .merge(totals, on="country", how="left")
        .merge(monthly_vol, on="country", how="left")
        .merge(avg_prices, on="country", how="left")
    )
    cluster_df["avg_price"] = cluster_df["avg_price"].fillna(0.0)
    cluster_df = cluster_df[[
        "country", "cluster", "cluster_name",
        "total_volume", "avg_monthly_volume", "total_value", "avg_price",
    ]]
    cluster_df = cluster_df.sort_values(["cluster", "total_value"], ascending=[True, False]).reset_index(drop=True)
    return cluster_df


def run_full_clustering(df: pd.DataFrame) -> dict:
    """Jalankan full clustering pipeline."""
    print("=" * 60)
    print("🎯 CLUSTERING PIPELINE (DTW + K-Means)")
    print("=" * 60)

    # 1. Prepare data
    ts_array, country_names, dates = prepare_clustering_data(df)

    # 2. Scale (pertahankan TimeSeriesScalerMeanVariance agar kluster identik dengan Gambar 4.1)
    scaler = TimeSeriesScalerMeanVariance()
    ts_scaled = scaler.fit_transform(ts_array)

    # 3. Find optimal K
    k_results = find_optimal_k(ts_scaled)

    # 4. Run clustering with optimal K
    model, labels = run_clustering(ts_scaled, k_results["optimal_k"])

    # 5. Deterministic ordering sesuai Laporan Bab IV (Kluster 1 = Pasar Utama, Kluster 2 = Pasar Berkembang)
    labels, cluster_centers = _reorder_clusters(labels, model, country_names, df)

    # 6. Summary
    cluster_summary = create_cluster_summary(labels, country_names, df)
    cluster_summary.to_csv(config.CLUSTERING_RESULTS_FILE, index=False)

    # 7. Plots
    plot_dir = config.RESULTS_DIR / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    plot_elbow_silhouette(k_results, save_path=plot_dir / "elbow_silhouette.png")
    plot_clusters(
        ts_scaled, labels, model, country_names,
        cluster_summary=cluster_summary,
        save_path=plot_dir / "cluster_visualization.png",
    )

    print(f"\n📋 Cluster Summary:")
    for k in range(k_results["optimal_k"]):
        members = cluster_summary[cluster_summary["cluster"] == k]
        print(f"\n   {_cluster_display_name(k)} — {len(members)} negara:")
        for _, row in members.head(5).iterrows():
            print(f"   - {row['country']} (avg {row['avg_monthly_volume']:,.1f} ton/bulan, FOB ${row['total_value']:,.0f})")
        if len(members) > 5:
            print(f"   ... (+{len(members)-5} negara lainnya)")

    # Save model lengkap dengan ts_scaled & cluster_centers untuk visualisasi interaktif app.py
    model_path = config.MODEL_DIR / "clustering_model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({
            "model": model,
            "scaler": scaler,
            "labels": labels,
            "country_names": country_names,
            "ts_scaled": ts_scaled,
            "cluster_centers": cluster_centers,
            "dates": [pd.Timestamp(d).strftime("%Y-%m-%d") for d in dates],
            "cluster_labels": config.CLUSTER_LABELS,
            "k_search_results": k_results,
        }, f)
    print(f"\n✅ Model disimpan: {model_path}")

    return {
        "model": model,
        "labels": labels,
        "country_names": country_names,
        "optimal_k": k_results["optimal_k"],
        "cluster_summary": cluster_summary,
        "k_search_results": k_results,
        "scaler": scaler,
        "ts_scaled": ts_scaled,
        "cluster_centers": cluster_centers,
        "dates": dates,
    }


if __name__ == "__main__":
    df = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    run_full_clustering(df)

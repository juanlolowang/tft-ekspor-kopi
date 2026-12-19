"""
Streamlit Dashboard — Ekspor Kopi Indonesia
=============================================
Dashboard interaktif sesuai Laporan Penelitian:
- Overview dengan filter rentang tahun & negara tujuan (satuan ton & USD FOB)
- EDA pola musiman, tren tahunan, jenis kopi, dan korelasi fitur
- Clustering DTW + K-Means: Pasar Utama vs Pasar Berkembang (interaktif + barycenter)
- Prediksi TFT: eksplorasi interaktif (historis, prediksi vs aktual, P10–P90, proyeksi 2025),
  Variable Importance (VSN), Training vs Validation Loss, serta baseline SARIMA/LSTM
- Perbandingan model menggunakan 3 metrik laporan: MAE, RMSE, dan R²
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TFT Ekspor Kopi Indonesia",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .main { font-family: 'Inter', sans-serif; }

    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 24px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,0,0,0.3);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .metric-card h3 {
        font-size: 13px;
        color: #8892b0;
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card h1 {
        font-size: 30px;
        color: #64ffda;
        margin: 0;
        font-weight: 700;
    }
    .metric-card p {
        font-size: 12px;
        color: #a8b2d1;
        margin: 6px 0 0 0;
    }

    .header-container {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 36px;
        border-radius: 20px;
        margin-bottom: 26px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .header-container h1 {
        color: #64ffda;
        font-size: 28px;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .header-container p {
        color: #a8b2d1;
        font-size: 15px;
    }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 10px 20px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Data Loading
# ─────────────────────────────────────────────
@st.cache_data
def load_data():
    """Load semua data hasil pipeline."""
    data = {}

    if config.RAW_DATA_FILE.exists():
        data["raw"] = pd.read_csv(config.RAW_DATA_FILE, parse_dates=["date"])
    if config.PROCESSED_DATA_FILE.exists():
        data["processed"] = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    if config.CLUSTERING_RESULTS_FILE.exists():
        data["clusters"] = pd.read_csv(config.CLUSTERING_RESULTS_FILE)
    if config.EVALUATION_RESULTS_FILE.exists():
        data["evaluation"] = pd.read_csv(config.EVALUATION_RESULTS_FILE)

    baseline_file = config.RESULTS_DIR / "baseline_results.csv"
    if baseline_file.exists():
        data["baselines"] = pd.read_csv(baseline_file)

    if config.TFT_PREDICTIONS_FILE.exists():
        data["tft_preds"] = pd.read_csv(config.TFT_PREDICTIONS_FILE)
    if config.TFT_FUTURE_FORECAST_FILE.exists():
        data["tft_future"] = pd.read_csv(config.TFT_FUTURE_FORECAST_FILE)
    if config.TFT_IMPORTANCE_FILE.exists():
        data["tft_importance"] = pd.read_csv(config.TFT_IMPORTANCE_FILE)
    if config.TFT_LOSS_HISTORY_FILE.exists():
        data["tft_loss"] = pd.read_csv(config.TFT_LOSS_HISTORY_FILE)

    return data


def load_cluster_model():
    model_path = config.MODEL_DIR / "clustering_model.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


def _get_vol_col(df: pd.DataFrame) -> str:
    return "volume_ton" if "volume_ton" in df.columns else "volume_kg"


def _fmt_ton(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.2f}M ton"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K ton"
    return f"{val:,.0f} ton"


def _fmt_usd(val: float) -> str:
    if val >= 1e9:
        return f"${val / 1e9:.2f}B"
    if val >= 1e6:
        return f"${val / 1e6:.2f}M"
    return f"${val:,.0f}"


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <h1>☕ Temporal Fusion Transformer — Ekspor Kopi Indonesia</h1>
    <p>Klustering & Prediksi Tren Ekspor Kopi Indonesia menggunakan TFT, DTW K-Means, SARIMA & LSTM (2014–2024)</p>
</div>
""", unsafe_allow_html=True)

data = load_data()
if not data:
    st.error("⚠️ Data belum tersedia. Jalankan `python run_pipeline.py` terlebih dahulu.")
    st.stop()

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🔍 EDA", "🎯 Clustering", "📈 Prediksi", "🏆 Perbandingan"
])

# ════════════════════════════════════════════
# TAB 1: OVERVIEW (Filter Waktu & Negara)
# ════════════════════════════════════════════
with tab1:
    df_ov_base = data.get("raw") if data.get("raw") is not None else data.get("processed")
    if df_ov_base is not None:
        vol_col = _get_vol_col(df_ov_base)
        min_yr = int(df_ov_base["year"].min())
        max_yr = int(df_ov_base["year"].max())
        all_countries = sorted(df_ov_base["country"].unique().tolist())

        # Filter waktu & negara sesuai deskripsi Bab IV Laporan
        fcol1, fcol2 = st.columns([1, 2])
        with fcol1:
            year_range = st.slider(
                "Filter Rentang Tahun",
                min_value=min_yr,
                max_value=max_yr,
                value=(min_yr, max_yr),
                key="overview_year_filter",
            )
        with fcol2:
            selected_countries = st.multiselect(
                "Filter Negara Tujuan (kosongkan untuk semua negara)",
                options=all_countries,
                default=[],
                key="overview_country_filter",
            )

        df_ov = df_ov_base[
            (df_ov_base["year"] >= year_range[0]) & (df_ov_base["year"] <= year_range[1])
        ]
        if selected_countries:
            df_ov = df_ov[df_ov["country"].isin(selected_countries)]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Volume</h3>
                <h1>{_fmt_ton(df_ov[vol_col].sum())}</h1>
            </div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Nilai FOB</h3>
                <h1>{_fmt_usd(df_ov['value_usd'].sum())}</h1>
            </div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Negara Tujuan</h3>
                <h1>{df_ov['country'].nunique()}</h1>
            </div>""", unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <h3>Periode</h3>
                <h1>{year_range[0]}–{year_range[1]}</h1>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # Tren agregat bulanan
        monthly = df_ov.groupby("date").agg(
            volume=(vol_col, "sum"), value=("value_usd", "sum")
        ).reset_index()

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=("Volume Ekspor (ton)", "Nilai Ekspor FOB (USD)"),
            vertical_spacing=0.08,
        )
        fig.add_trace(go.Scatter(
            x=monthly["date"], y=monthly["volume"],
            fill="tozeroy", name="Volume (ton)",
            line=dict(color="#64ffda", width=2),
            fillcolor="rgba(100,255,218,0.1)",
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=monthly["date"], y=monthly["value"],
            fill="tozeroy", name="Nilai FOB (USD)",
            line=dict(color="#f48fb1", width=2),
            fillcolor="rgba(244,143,177,0.1)",
        ), row=2, col=1)
        fig.update_layout(
            height=500, template="plotly_dark", showlegend=False,
            title="Tren Ekspor Kopi Indonesia (Agregat Bulanan)",
        )
        st.plotly_chart(fig, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            country_vol = df_ov.groupby("country")[vol_col].sum().sort_values(ascending=True).tail(10)
            fig = px.bar(
                x=country_vol.values, y=country_vol.index, orientation="h",
                title="Top 10 Negara — Volume (ton)", color=country_vol.values,
                color_continuous_scale="teal",
            )
            fig.update_layout(
                template="plotly_dark", height=400, showlegend=False,
                coloraxis_showscale=False, yaxis_title="", xaxis_title="Volume (ton)",
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            country_val = df_ov.groupby("country")["value_usd"].sum().sort_values(ascending=True).tail(10)
            fig = px.bar(
                x=country_val.values, y=country_val.index, orientation="h",
                title="Top 10 Negara — Nilai FOB (USD)", color=country_val.values,
                color_continuous_scale="magenta",
            )
            fig.update_layout(
                template="plotly_dark", height=400, showlegend=False,
                coloraxis_showscale=False, yaxis_title="", xaxis_title="Nilai FOB (USD)",
            )
            st.plotly_chart(fig, width="stretch")

# ════════════════════════════════════════════
# TAB 2: EDA
# ════════════════════════════════════════════
with tab2:
    df_eda = data.get("processed") if data.get("processed") is not None else data.get("raw")
    if df_eda is not None:
        vol_col = _get_vol_col(df_eda)
        st.subheader("🔍 Exploratory Data Analysis")

        selected_country = st.selectbox(
            "Pilih Negara", ["Semua"] + sorted(df_eda["country"].unique().tolist()),
            key="eda_country",
        )
        df_filtered = df_eda if selected_country == "Semua" else df_eda[df_eda["country"] == selected_country]

        type_monthly = df_filtered.groupby(["date", "coffee_type"])[vol_col].sum().reset_index()
        fig = px.line(
            type_monthly, x="date", y=vol_col, color="coffee_type",
            title=f"Volume Ekspor (ton) — {'Semua Negara' if selected_country == 'Semua' else selected_country}",
            labels={vol_col: "Volume (ton)", "date": "Bulan", "coffee_type": "Jenis Kopi"},
            color_discrete_map={"Robusta": "#8B4513", "Arabica": "#D4A574"},
        )
        fig.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig, width="stretch")

        col1, col2 = st.columns(2)
        with col1:
            monthly_agg = df_filtered.groupby(["date", "month"])[vol_col].sum().reset_index()
            month_names = {
                1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
                7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
            }
            monthly_agg["bulan"] = monthly_agg["month"].map(month_names)
            fig = px.box(
                monthly_agg, x="bulan", y=vol_col, title="Pola Musiman (Volume ton)",
                labels={vol_col: "Volume (ton)", "bulan": "Bulan"},
                category_orders={"bulan": list(month_names.values())},
                color_discrete_sequence=["#64ffda"],
            )
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, width="stretch")

        with col2:
            yearly = df_filtered.groupby("year")[vol_col].sum().reset_index()
            fig = px.bar(
                yearly, x="year", y=vol_col, title="Volume Tahunan (ton)",
                labels={vol_col: "Volume (ton)", "year": "Tahun"},
                color=vol_col, color_continuous_scale="teal",
            )
            fig.update_layout(template="plotly_dark", height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")

        if "volume_rolling_3m" in df_eda.columns:
            st.subheader("Korelasi Fitur")
            numeric_cols = [
                vol_col, "value_usd", "price_per_kg", "global_coffee_price",
                "usd_idr_rate", "production", "yoy_growth", "volume_share",
            ]
            cols = [c for c in numeric_cols if c in df_eda.columns]
            corr = df_eda[cols].corr()
            fig = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                title="Heatmap Korelasi Fitur", aspect="auto",
            )
            fig.update_layout(template="plotly_dark", height=520)
            st.plotly_chart(fig, width="stretch")

# ════════════════════════════════════════════
# TAB 3: CLUSTERING
# ════════════════════════════════════════════
with tab3:
    st.subheader("🎯 Hasil Clustering Negara Tujuan — DTW + K-Means")

    clusters = data.get("clusters")
    cluster_model_data = load_cluster_model()

    if clusters is not None:
        n_clusters = int(clusters["cluster"].nunique())
        cols = st.columns(n_clusters)
        cluster_colors = ["#64ffda", "#f48fb1", "#bb86fc", "#ffd54f", "#4fc3f7"]

        for i, col in enumerate(cols):
            c_data = clusters[clusters["cluster"] == i]
            c_label = config.CLUSTER_LABELS.get(i, f"Kluster {i+1}")
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {cluster_colors[i % len(cluster_colors)]}">
                    <h3>Kluster {i+1} — {c_label}</h3>
                    <h1>{len(c_data)} negara</h1>
                    <p>Total FOB: {_fmt_usd(c_data['total_value'].sum())}</p>
                </div>""", unsafe_allow_html=True)

        st.markdown("---")

        for i in range(n_clusters):
            c_data = clusters[clusters["cluster"] == i].copy()
            c_label = config.CLUSTER_LABELS.get(i, f"Kluster {i+1}")
            display_cols = {
                "country": "Negara",
                "total_volume": "Total Volume (ton)",
                "avg_monthly_volume": "Rata-rata Volume/Bulan (ton)",
                "total_value": "Total Nilai FOB (USD)",
                "avg_price": "Rata-rata Harga ($/kg)",
            }
            c_disp = c_data[list(display_cols.keys())].rename(columns=display_cols)
            with st.expander(f"📋 Kluster {i+1} ({c_label}) — {len(c_data)} negara", expanded=True):
                st.dataframe(
                    c_disp.style.format({
                        "Total Volume (ton)": "{:,.2f}",
                        "Rata-rata Volume/Bulan (ton)": "{:,.2f}",
                        "Total Nilai FOB (USD)": "${:,.0f}",
                        "Rata-rata Harga ($/kg)": "${:.2f}",
                    }),
                    width="stretch",
                    hide_index=True,
                )

        # Visualisasi interaktif time series + barycenter dari clustering_model.pkl
        if isinstance(cluster_model_data, dict):
            ts_scaled = cluster_model_data.get("ts_scaled")
            labels = cluster_model_data.get("labels")
            country_names = cluster_model_data.get("country_names")
            centers = cluster_model_data.get("cluster_centers")
            dates = cluster_model_data.get("dates")

            if ts_scaled is not None and labels is not None:
                st.subheader("Visualisasi Pola Time Series per Kluster (Interaktif)")
                x_axis = dates if dates is not None else list(range(ts_scaled.shape[1]))
                fig = go.Figure()
                for k in range(n_clusters):
                    c_label = config.CLUSTER_LABELS.get(k, f"Kluster {k+1}")
                    color = cluster_colors[k % len(cluster_colors)]
                    members = np.where(labels == k)[0]
                    for j, idx in enumerate(members):
                        name = country_names[idx] if country_names else f"Series {idx}"
                        fig.add_trace(go.Scatter(
                            x=x_axis, y=ts_scaled[idx].ravel(), mode="lines",
                            name=f"Kluster {k+1} ({c_label})" if j == 0 else name,
                            hovertemplate=f"<b>{name}</b><br>Tanggal: %{{x}}<br>Z-score: %{{y:.2f}}<extra></extra>",
                            line=dict(color=color, width=1),
                            opacity=0.35, legendgroup=f"k{k}",
                            showlegend=(j == 0),
                        ))
                    if centers is not None:
                        fig.add_trace(go.Scatter(
                            x=x_axis, y=centers[k].ravel(), mode="lines",
                            name=f"Barycenter Kluster {k+1}",
                            line=dict(color=color, width=3.2, dash="dash"),
                            legendgroup=f"k{k}",
                        ))
                fig.update_layout(
                    template="plotly_dark", height=500,
                    title="Pola Nilai Ekspor per Kluster (Normalized + Barycenter)",
                    xaxis_title="Bulan (2014–2024)", yaxis_title="Nilai Ekspor (normalized)",
                )
                st.plotly_chart(fig, width="stretch")

        for plot_name in ["elbow_silhouette.png", "cluster_visualization.png"]:
            plot_path = config.RESULTS_DIR / "plots" / plot_name
            if plot_path.exists():
                st.image(str(plot_path), width="stretch")
    else:
        st.info("Jalankan clustering terlebih dahulu: `python run_pipeline.py`")

# ════════════════════════════════════════════
# TAB 4: PREDIKSI TFT & BASELINE
# ════════════════════════════════════════════
with tab4:
    st.subheader("📈 Hasil Prediksi — Temporal Fusion Transformer")

    tft_preds = data.get("tft_preds")
    tft_future = data.get("tft_future")
    df_hist = data.get("processed")

    if tft_preds is not None and df_hist is not None:
        st.markdown("#### 🔎 Eksplorasi Prediksi & Proyeksi Interaktif per Pasar")
        sel_col1, sel_col2 = st.columns(2)
        with sel_col1:
            countries_avail = sorted(tft_preds["country"].unique().tolist())
            default_idx = countries_avail.index("United States") if "United States" in countries_avail else 0
            p_country = st.selectbox("Pilih Negara Tujuan", countries_avail, index=default_idx, key="tft_country")
        with sel_col2:
            types_avail = sorted(tft_preds[tft_preds["country"] == p_country]["coffee_type"].unique().tolist())
            p_type = st.selectbox("Pilih Jenis Kopi", types_avail, key="tft_type")

        gid = f"{p_country}__{p_type}"
        g_hist = df_hist[df_hist["group_id"] == gid].sort_values("date")
        g_hist_recent = g_hist[g_hist["date"] >= "2021-01-01"]
        g_pred = tft_preds[tft_preds["group_id"] == gid].sort_values("date").copy()
        g_pred["date"] = pd.to_datetime(g_pred["date"])

        # Metrik lokal untuk series terpilih
        m1, m2, m3 = st.columns(3)
        if len(g_pred) > 0:
            s_mae = mean_absolute_error(g_pred["actual"], g_pred["predicted"])
            s_rmse = np.sqrt(mean_squared_error(g_pred["actual"], g_pred["predicted"]))
            s_r2 = r2_score(g_pred["actual"], g_pred["predicted"]) if len(g_pred) > 1 else 0.0
            m1.metric("MAE (Test Mei–Okt 2023)", f"${s_mae:,.2f}")
            m2.metric("RMSE (Test Mei–Okt 2023)", f"${s_rmse:,.2f}")
            m3.metric("R² (Test Mei–Okt 2023)", f"{s_r2:.4f}")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=g_hist_recent["date"], y=g_hist_recent["value_usd"],
            mode="lines", name="Data Historis (Aktual)",
            line=dict(color="#64ffda", width=2.2),
        ))
        if len(g_pred) > 0:
            fig.add_trace(go.Scatter(
                x=pd.concat([g_pred["date"], g_pred["date"][::-1]]),
                y=pd.concat([g_pred["p90"], g_pred["p10"][::-1]]),
                fill="toself", fillcolor="rgba(244,143,177,0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Interval P10–P90 (Test)",
            ))
            fig.add_trace(go.Scatter(
                x=g_pred["date"], y=g_pred["predicted"],
                mode="lines+markers", name="Prediksi TFT (Test Set)",
                line=dict(color="#f48fb1", width=2.5, dash="dash"),
            ))
        if tft_future is not None:
            g_fut = tft_future[tft_future["group_id"] == gid].sort_values("date").copy()
            g_fut["date"] = pd.to_datetime(g_fut["date"])
            if len(g_fut) > 0:
                fig.add_trace(go.Scatter(
                    x=pd.concat([g_fut["date"], g_fut["date"][::-1]]),
                    y=pd.concat([g_fut["p90"], g_fut["p10"][::-1]]),
                    fill="toself", fillcolor="rgba(187,134,252,0.18)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="Interval P10–P90 (2025)",
                ))
                fig.add_trace(go.Scatter(
                    x=g_fut["date"], y=g_fut["predicted"],
                    mode="lines+markers", name="Proyeksi TFT (Jan–Jun 2025)",
                    line=dict(color="#bb86fc", width=2.5, dash="dot"),
                ))

        fig.update_layout(
            template="plotly_dark", height=460,
            title=f"Tren Historis, Evaluasi Test, dan Proyeksi 2025 — {p_country} ({p_type})",
            xaxis_title="Bulan", yaxis_title="Nilai Ekspor FOB (USD)",
        )
        st.plotly_chart(fig, width="stretch")

    # Variable Importance (VSN) & Training vs Validation Loss
    st.markdown("---")
    st.markdown("#### 🧠 Interpretabilitas (VSN) & Konvergensi Pelatihan TFT")
    icol1, icol2 = st.columns(2)
    with icol1:
        imp_df = data.get("tft_importance")
        if imp_df is not None and len(imp_df) > 0:
            top_imp = imp_df.head(10).sort_values("importance", ascending=True)
            fig = px.bar(
                top_imp, x="importance", y="feature", orientation="h",
                title="Variable Importance (TFT Variable Selection Network)",
                labels={"importance": "Bobot Kepentingan", "feature": "Fitur"},
                color="importance", color_continuous_scale="viridis",
            )
            fig.update_layout(template="plotly_dark", height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        else:
            imp_plot = config.RESULTS_DIR / "plots" / "variable_importance.png"
            if imp_plot.exists():
                st.image(str(imp_plot), width="stretch")

    with icol2:
        loss_df = data.get("tft_loss")
        if loss_df is not None and len(loss_df) > 0:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=loss_df["epoch"], y=loss_df["train_loss"],
                mode="lines", name="Training Loss", line=dict(color="#64ffda", width=2.2),
            ))
            fig.add_trace(go.Scatter(
                x=loss_df["epoch"], y=loss_df["val_loss"],
                mode="lines", name="Validation Loss", line=dict(color="#f48fb1", width=2.2),
            ))
            fig.update_layout(
                template="plotly_dark", height=400,
                title="Training vs Validation Loss (TFT)",
                xaxis_title="Epoch", yaxis_title="Quantile Loss",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            loss_plot = config.RESULTS_DIR / "plots" / "training_loss.png"
            if loss_plot.exists():
                st.image(str(loss_plot), width="stretch")

    # Ringkasan top 6 pasar ekspor
    tft_plot = config.RESULTS_DIR / "plots" / "tft_predictions.png"
    if tft_plot.exists():
        st.image(str(tft_plot), caption="Prediksi TFT vs Aktual — Top 6 Pasar Ekspor (Test Set Mei–Okt 2023)", width="stretch")

    # Prediksi Baseline Models
    baselines = data.get("baselines")
    if baselines is not None:
        st.markdown("---")
        st.subheader("Prediksi Baseline Models (SARIMA & LSTM)")
        bcol1, bcol2 = st.columns(2)
        with bcol1:
            model_select = st.selectbox("Model Baseline", sorted(baselines["model"].unique().tolist()), key="bl_model")
        m_data = baselines[baselines["model"] == model_select]
        with bcol2:
            avail_groups = sorted(m_data["group_id"].unique().tolist())
            selected_groups = st.multiselect(
                "Pilih Pasar (maks. 6 grafik, kosongkan untuk top 6)",
                options=avail_groups, default=[], key="bl_groups",
            )

        if not selected_groups:
            sample_groups = (
                m_data.groupby("group_id")["actual"].sum()
                .sort_values(ascending=False).head(6).index.tolist()
            )
        else:
            sample_groups = selected_groups[:6]

        cols = st.columns(3)
        for i, group in enumerate(sample_groups):
            with cols[i % 3]:
                g_data = m_data[m_data["group_id"] == group].sort_values("horizon")
                x_vals = g_data["date"] if "date" in g_data.columns else g_data["horizon"]
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_vals, y=g_data["actual"], mode="lines+markers",
                    name="Aktual", line=dict(color="#64ffda"),
                ))
                fig.add_trace(go.Scatter(
                    x=x_vals, y=g_data["predicted"], mode="lines+markers",
                    name=f"Prediksi {model_select}", line=dict(color="#f48fb1", dash="dash"),
                ))
                fig.update_layout(
                    template="plotly_dark", height=300,
                    title=group.replace("__", " — "),
                    xaxis_title="Bulan (Test Set)", yaxis_title="Nilai FOB (USD)",
                )
                st.plotly_chart(fig, width="stretch")
    else:
        st.info("Data prediksi baseline belum tersedia. Jalankan pipeline terlebih dahulu.")

# ════════════════════════════════════════════
# TAB 5: PERBANDINGAN (MAE, RMSE, R²)
# ════════════════════════════════════════════
with tab5:
    st.subheader("🏆 Perbandingan Model — Test Set Mei–Okt 2023")

    evaluation = data.get("evaluation")
    if evaluation is not None:
        eval_cols = [c for c in ["Model", "MAE", "RMSE", "R2"] if c in evaluation.columns]
        eval_df = evaluation[eval_cols].copy()

        fmt_map = {"MAE": "{:,.2f}", "RMSE": "{:,.2f}", "R2": "{:.4f}"}
        st.dataframe(
            eval_df.style.format(fmt_map)
            .highlight_min(subset=["MAE", "RMSE"], color="#1b5e20", axis=0)
            .highlight_max(subset=["R2"], color="#1b5e20", axis=0),
            width="stretch",
            hide_index=True,
        )

        st.markdown("---")

        cols = st.columns(3)
        for col, metric in zip(cols, ["MAE", "RMSE", "R2"]):
            with col:
                fig = px.bar(
                    eval_df, x="Model", y=metric, color="Model",
                    color_discrete_map={"TFT": "#64ffda", "SARIMA": "#f48fb1", "LSTM": "#bb86fc"},
                    title=f"{metric} ({'lebih tinggi lebih baik' if metric == 'R2' else 'lebih rendah lebih baik'})",
                    text_auto=(".4f" if metric == "R2" else ",.0f"),
                )
                fig.update_layout(template="plotly_dark", height=370, showlegend=False)
                st.plotly_chart(fig, width="stretch")

        best_mae = eval_df.loc[eval_df["MAE"].idxmin(), "Model"]
        best_rmse = eval_df.loc[eval_df["RMSE"].idxmin(), "Model"]
        best_r2_idx = eval_df["R2"].idxmax()
        best_r2_model = eval_df.loc[best_r2_idx, "Model"]
        best_r2_val = eval_df.loc[best_r2_idx, "R2"]

        st.success(
            f"🏆 **Model terbaik** — MAE: **{best_mae}** | RMSE: **{best_rmse}** | "
            f"R²: **{best_r2_model} ({best_r2_val:.4f} / {best_r2_val*100:.2f}%)**"
        )

        comp_plot = config.RESULTS_DIR / "plots" / "model_comparison.png"
        if comp_plot.exists():
            st.image(str(comp_plot), width="stretch")
    else:
        comp_plot = config.RESULTS_DIR / "plots" / "model_comparison.png"
        if comp_plot.exists():
            st.image(str(comp_plot), width="stretch")
        else:
            st.info("Hasil evaluasi belum tersedia. Jalankan pipeline lengkap terlebih dahulu.")

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ☕ Info Proyek")
    df_sb = data.get("raw") if data.get("raw") is not None else data.get("processed")
    n_countries_sb = df_sb["country"].nunique() if df_sb is not None else 57
    n_rows_sb = len(df_sb) if df_sb is not None else 15048
    start_yr = int(df_sb["date"].min().year) if df_sb is not None else 2014
    end_yr = int(df_sb["date"].max().year) if df_sb is not None else 2024

    st.markdown(f"""
    **Penerapan Algoritma Temporal Fusion Transformer untuk Klustering dan Prediksi Tren Ekspor Kopi Indonesia**

    ---
    **Metode:**
    - 🎯 Clustering: DTW + K-Means (2 Kluster: *Pasar Utama* & *Pasar Berkembang*)
    - 🧠 Prediksi: TFT (50 epoch, VSN, Quantile Loss)
    - 📉 Baseline: SARIMA, LSTM
    - 📊 Evaluasi: MAE, RMSE, R²

    **Data:**
    - Sumber: BPS, OEC & Kemendag
    - Periode: {start_yr}–{end_yr} (bulanan)
    - Total data: {n_rows_sb:,} baris
    - Negara tujuan: {n_countries_sb} negara
    - Satuan: Volume (**ton**) & Nilai FOB (**USD**)
    - Jenis kopi: Robusta & Arabica
    - Split: 70% Train / 15% Val / 15% Test

    ---
    """)

    st.markdown("### 🔄 Pipeline")
    st.code("python run_pipeline.py", language="bash")
    st.markdown("### ▶️ Dashboard")
    st.code("streamlit run app.py", language="bash")

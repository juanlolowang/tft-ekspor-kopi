"""
Streamlit Dashboard — Ekspor Kopi Indonesia
=============================================
Dashboard interaktif untuk visualisasi clustering & prediksi TFT.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import sys
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TFT Ekspor Kopi Indonesia",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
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
        font-size: 14px; 
        color: #8892b0; 
        margin-bottom: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card h1 { 
        font-size: 32px; 
        color: #64ffda; 
        margin: 0;
        font-weight: 700;
    }
    
    .header-container {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 40px;
        border-radius: 20px;
        margin-bottom: 30px;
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
        color: #8892b0; 
        font-size: 16px;
    }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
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
    """Load semua data yang dibutuhkan."""
    data = {}
    
    # Raw data
    if config.RAW_DATA_FILE.exists():
        data["raw"] = pd.read_csv(config.RAW_DATA_FILE, parse_dates=["date"])
    
    # Processed data
    if config.PROCESSED_DATA_FILE.exists():
        data["processed"] = pd.read_csv(config.PROCESSED_DATA_FILE, parse_dates=["date"])
    
    # Clustering results
    if config.CLUSTERING_RESULTS_FILE.exists():
        data["clusters"] = pd.read_csv(config.CLUSTERING_RESULTS_FILE)
    
    # Evaluation results
    if config.EVALUATION_RESULTS_FILE.exists():
        data["evaluation"] = pd.read_csv(config.EVALUATION_RESULTS_FILE)
    
    # Baseline results
    baseline_file = config.RESULTS_DIR / "baseline_results.csv"
    if baseline_file.exists():
        data["baselines"] = pd.read_csv(baseline_file)
    
    return data


def load_cluster_model():
    model_path = config.MODEL_DIR / "clustering_model.pkl"
    if model_path.exists():
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <h1>☕ Temporal Fusion Transformer — Ekspor Kopi Indonesia</h1>
    <p>Klustering & Prediksi Tren Ekspor Kopi Indonesia menggunakan TFT, DTW K-Means, SARIMA & LSTM</p>
</div>
""", unsafe_allow_html=True)

# Load data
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
# TAB 1: OVERVIEW
# ════════════════════════════════════════════
with tab1:
    df = data.get("raw") if data.get("raw") is not None else data.get("processed")
    if df is not None:
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            total_vol = df["volume_kg"].sum()
            if total_vol >= 1e9:
                vol_str = f"{total_vol/1e9:.2f}B kg"
            elif total_vol >= 1e6:
                vol_str = f"{total_vol/1e6:.2f}M kg"
            else:
                vol_str = f"{total_vol:,.0f} kg"
                
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Volume</h3>
                <h1>{vol_str}</h1>
            </div>""", unsafe_allow_html=True)
        
        with col2:
            total_val = df["value_usd"].sum()
            if total_val >= 1e9:
                val_str = f"${total_val/1e9:.2f}B"
            elif total_val >= 1e6:
                val_str = f"${total_val/1e6:.2f}M"
            else:
                val_str = f"${total_val:,.0f}"
                
            st.markdown(f"""
            <div class="metric-card">
                <h3>Total Nilai</h3>
                <h1>{val_str}</h1>
            </div>""", unsafe_allow_html=True)
        
        with col3:
            n_countries = df["country"].nunique()
            st.markdown(f"""
            <div class="metric-card">
                <h3>Negara Tujuan</h3>
                <h1>{n_countries}</h1>
            </div>""", unsafe_allow_html=True)
        
        with col4:
            date_range = f"{df['date'].min().strftime('%Y')}–{df['date'].max().strftime('%Y')}"
            st.markdown(f"""
            <div class="metric-card">
                <h3>Periode</h3>
                <h1>{date_range}</h1>
            </div>""", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Tren agregat
        monthly = df.groupby("date").agg(volume=("volume_kg", "sum"), value=("value_usd", "sum")).reset_index()
        
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("Volume Ekspor (kg)", "Nilai Ekspor (USD)"),
                           vertical_spacing=0.08)
        fig.add_trace(go.Scatter(x=monthly["date"], y=monthly["volume"],
                                fill="tozeroy", name="Volume", line=dict(color="#64ffda", width=2),
                                fillcolor="rgba(100,255,218,0.1)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=monthly["date"], y=monthly["value"],
                                fill="tozeroy", name="Nilai", line=dict(color="#f48fb1", width=2),
                                fillcolor="rgba(244,143,177,0.1)"), row=2, col=1)
        fig.update_layout(height=500, template="plotly_dark", showlegend=False,
                         title="Tren Ekspor Kopi Indonesia (Agregat Bulanan)")
        st.plotly_chart(fig, width="stretch")
        
        # Top countries
        col1, col2 = st.columns(2)
        with col1:
            country_vol = df.groupby("country")["volume_kg"].sum().sort_values(ascending=True).tail(10)
            fig = px.bar(x=country_vol.values, y=country_vol.index, orientation="h",
                        title="Top 10 Negara — Volume", color=country_vol.values,
                        color_continuous_scale="teal")
            fig.update_layout(template="plotly_dark", height=400, showlegend=False,
                            coloraxis_showscale=False, yaxis_title="", xaxis_title="Volume (kg)")
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            country_val = df.groupby("country")["value_usd"].sum().sort_values(ascending=True).tail(10)
            fig = px.bar(x=country_val.values, y=country_val.index, orientation="h",
                        title="Top 10 Negara — Nilai", color=country_val.values,
                        color_continuous_scale="magenta")
            fig.update_layout(template="plotly_dark", height=400, showlegend=False,
                            coloraxis_showscale=False, yaxis_title="", xaxis_title="Nilai (USD)")
            st.plotly_chart(fig, width="stretch")

# ════════════════════════════════════════════
# TAB 2: EDA
# ════════════════════════════════════════════
with tab2:
    df = data.get("processed") if data.get("processed") is not None else data.get("raw")
    if df is not None:
        st.subheader("🔍 Exploratory Data Analysis")
        
        # Country selector
        selected_country = st.selectbox("Pilih Negara", ["Semua"] + sorted(df["country"].unique().tolist()))
        
        if selected_country != "Semua":
            df_filtered = df[df["country"] == selected_country]
        else:
            df_filtered = df
        
        # Time series per tipe kopi
        type_monthly = df_filtered.groupby(["date", "coffee_type"])["volume_kg"].sum().reset_index()
        fig = px.line(type_monthly, x="date", y="volume_kg", color="coffee_type",
                     title=f"Volume Ekspor — {'Semua Negara' if selected_country == 'Semua' else selected_country}",
                     color_discrete_map={"Robusta": "#8B4513", "Arabica": "#D4A574"})
        fig.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig, width="stretch")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Seasonal boxplot
            monthly_agg = df_filtered.groupby(["date", "month"])["volume_kg"].sum().reset_index()
            month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"Mei",6:"Jun",
                          7:"Jul",8:"Agu",9:"Sep",10:"Okt",11:"Nov",12:"Des"}
            monthly_agg["bulan"] = monthly_agg["month"].map(month_names)
            fig = px.box(monthly_agg, x="bulan", y="volume_kg", title="Pola Musiman",
                        category_orders={"bulan": list(month_names.values())},
                        color_discrete_sequence=["#64ffda"])
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, width="stretch")
        
        with col2:
            # Yearly trend
            yearly = df_filtered.groupby("year")["volume_kg"].sum().reset_index()
            fig = px.bar(yearly, x="year", y="volume_kg", title="Volume Tahunan",
                        color="volume_kg", color_continuous_scale="teal")
            fig.update_layout(template="plotly_dark", height=400, coloraxis_showscale=False)
            st.plotly_chart(fig, width="stretch")
        
        # Correlation heatmap
        if "volume_rolling_3m" in df.columns:
            st.subheader("Korelasi Fitur")
            numeric_cols = ["volume_kg", "value_usd", "price_per_kg", "global_coffee_price",
                           "usd_idr_rate", "yoy_growth", "volume_share"]
            cols = [c for c in numeric_cols if c in df.columns]
            corr = df[cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                           title="Heatmap Korelasi", aspect="auto")
            fig.update_layout(template="plotly_dark", height=500)
            st.plotly_chart(fig, width="stretch")

# ════════════════════════════════════════════
# TAB 3: CLUSTERING
# ════════════════════════════════════════════
with tab3:
    st.subheader("🎯 Hasil Clustering — DTW + K-Means")
    
    clusters = data.get("clusters")
    cluster_model_data = load_cluster_model()
    
    if clusters is not None:
        n_clusters = clusters["cluster"].nunique()
        
        # Cluster summary cards
        cols = st.columns(n_clusters)
        cluster_colors = ["#64ffda", "#f48fb1", "#bb86fc", "#ffd54f", "#4fc3f7"]
        
        for i, col in enumerate(cols):
            c_data = clusters[clusters["cluster"] == i]
            with col:
                st.markdown(f"""
                <div class="metric-card" style="border-left: 4px solid {cluster_colors[i % len(cluster_colors)]}">
                    <h3>Cluster {i+1}</h3>
                    <h1>{len(c_data)} negara</h1>
                </div>""", unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Cluster details
        for i in range(n_clusters):
            c_data = clusters[clusters["cluster"] == i]
            with st.expander(f"📋 Cluster {i+1} — {len(c_data)} negara", expanded=True):
                st.dataframe(c_data[["country", "total_volume", "avg_monthly_volume", "total_value", "avg_price"]].style.format({
                    "total_volume": "{:,.0f}",
                    "avg_monthly_volume": "{:,.0f}",
                    "total_value": "${:,.0f}",
                    "avg_price": "${:.2f}"
                }), width="stretch")
        
        # Cluster visualization
        if cluster_model_data:
            st.subheader("Visualisasi Cluster")
            ts_scaled = cluster_model_data.get("ts_scaled") if isinstance(cluster_model_data, dict) else None
            labels = cluster_model_data.get("labels") if isinstance(cluster_model_data, dict) else None
            country_names = cluster_model_data.get("country_names") if isinstance(cluster_model_data, dict) else None
            
            if ts_scaled is not None and labels is not None:
                fig = go.Figure()
                for k in range(n_clusters):
                    members = np.where(labels == k)[0]
                    for idx in members:
                        name = country_names[idx] if country_names else f"Series {idx}"
                        fig.add_trace(go.Scatter(
                            y=ts_scaled[idx].ravel(), mode="lines", name=name,
                            line=dict(color=cluster_colors[k % len(cluster_colors)], width=1),
                            opacity=0.5, legendgroup=f"Cluster {k+1}",
                            showlegend=(idx == members[0])
                        ))
                fig.update_layout(template="plotly_dark", height=500,
                                title="Time Series per Cluster (Normalized)",
                                xaxis_title="Bulan", yaxis_title="Nilai (normalized)")
                st.plotly_chart(fig, width="stretch")
        
        # Show saved plots
        for plot_name in ["elbow_silhouette.png", "cluster_visualization.png"]:
            plot_path = config.RESULTS_DIR / "plots" / plot_name
            if plot_path.exists():
                st.image(str(plot_path), width="stretch")
    else:
        st.info("Jalankan clustering terlebih dahulu: `python run_pipeline.py`")

# ════════════════════════════════════════════
# TAB 4: PREDIKSI
# ════════════════════════════════════════════
with tab4:
    st.subheader("📈 Hasil Prediksi — Temporal Fusion Transformer")
    
    # Show TFT prediction plots
    tft_plot = config.RESULTS_DIR / "plots" / "tft_predictions.png"
    if tft_plot.exists():
        st.image(str(tft_plot), caption="Prediksi TFT vs Aktual", width="stretch")
    
    # Baseline predictions
    baselines = data.get("baselines")
    if baselines is not None:
        st.subheader("Prediksi Baseline Models")
        
        model_select = st.selectbox("Model", baselines["model"].unique())
        m_data = baselines[baselines["model"] == model_select]
        
        # Sample predictions
        sample_groups = m_data["group_id"].unique()[:6]
        
        cols = st.columns(3)
        for i, group in enumerate(sample_groups):
            with cols[i % 3]:
                g_data = m_data[m_data["group_id"] == group].sort_values("horizon")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=g_data["horizon"], y=g_data["actual"],
                                        mode="lines+markers", name="Aktual", line=dict(color="#64ffda")))
                fig.add_trace(go.Scatter(x=g_data["horizon"], y=g_data["predicted"],
                                        mode="lines+markers", name=f"Prediksi {model_select}",
                                        line=dict(color="#f48fb1", dash="dash")))
                fig.update_layout(template="plotly_dark", height=300,
                                title=group.replace("__", " — "),
                                xaxis_title="Horizon", yaxis_title="Nilai Ekspor (USD)")
                st.plotly_chart(fig, width="stretch")
    else:
        st.info("Data prediksi belum tersedia. Jalankan pipeline terlebih dahulu.")

# ════════════════════════════════════════════
# TAB 5: PERBANDINGAN
# ════════════════════════════════════════════
with tab5:
    st.subheader("🏆 Perbandingan Model")
    
    evaluation = data.get("evaluation")
    if evaluation is not None:
        # Metrics table
        st.dataframe(evaluation.style.format({
            "MAE": "{:,.2f}", "RMSE": "{:,.2f}", "MAPE": "{:.2f}%", "R2": "{:.4f}"
        }).highlight_min(subset=["MAE", "RMSE", "MAPE"], color="#1b5e20", axis=0
        ).highlight_max(subset=["R2"], color="#1b5e20", axis=0),
        width="stretch")
        
        st.markdown("---")
        
        # Bar charts
        metrics = ["MAE", "RMSE", "MAPE", "R2"]
        cols = st.columns(4)
        
        for col, metric in zip(cols, metrics):
            with col:
                fig = px.bar(evaluation, x="Model", y=metric, color="Model",
                            color_discrete_map={"TFT": "#64ffda", "SARIMA": "#f48fb1", "LSTM": "#bb86fc"},
                            title=metric)
                fig.update_layout(template="plotly_dark", height=350, showlegend=False)
                st.plotly_chart(fig, width="stretch")
        
        # Best model highlight
        best_mae = evaluation.loc[evaluation["MAE"].idxmin(), "Model"]
        best_r2 = evaluation.loc[evaluation["R2"].idxmax(), "Model"]
        
        st.success(f"🏆 **Model terbaik (MAE)**: {best_mae} | **Model terbaik (R²)**: {best_r2}")
    else:
        # Show saved comparison plot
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
    start_yr = df_sb["date"].min().year if df_sb is not None else 2014
    end_yr = df_sb["date"].max().year if df_sb is not None else 2024
    
    st.markdown(f"""
    **Penerapan Algoritma Temporal Fusion Transformer untuk Klustering dan Prediksi Tren Ekspor Kopi Indonesia**
    
    ---
    **Metode:**
    - 🎯 Clustering: DTW + K-Means
    - 🧠 Prediksi: TFT
    - 📉 Baseline: SARIMA, LSTM
    
    **Data:**
    - Periode: {start_yr}–{end_yr}
    - Granularitas: Bulanan
    - {n_countries_sb} negara tujuan
    - Robusta & Arabica
    
    ---
    """)
    
    st.markdown("### 🔄 Pipeline")
    st.code("python run_pipeline.py", language="bash")
    st.markdown("### ▶️ Dashboard")
    st.code("streamlit run app.py", language="bash")

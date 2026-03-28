# ============================================================
#  EmotionOS — Founder's Intelligence Dashboard
#  app.py  |  Main entry point
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np

# ── Page config ── MUST be first Streamlit call ──────────────
st.set_page_config(
    page_title="EmotionOS Intelligence Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Local imports ────────────────────────────────────────────
from data_loader      import load_data, preprocess_data
from tab_home         import render_home
from tab_descriptive  import render_descriptive
from tab_diagnostic   import render_diagnostic
from tab_predictive   import render_predictive
from tab_clustering   import render_clustering
from tab_arm          import render_arm
from tab_predictor    import render_predictor

# ── Global CSS ───────────────────────────────────────────────
st.markdown("""
<style>
.main { background-color: #0f1117; }
section[data-testid="stSidebar"] { background-color: #1a1d2e; }
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2140, #252a45);
    border: 1px solid #3a3f6b;
    border-radius: 12px;
    padding: 16px;
}
button[data-baseweb="tab"] {
    font-size: 13px !important;
    font-weight: 600 !important;
}
h1, h2, h3 { color: #e8eaf6 !important; }
hr { border-color: #3a3f6b; }
.stAlert { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/brain.png", width=64)
    st.markdown("## 🧠 EmotionOS")
    st.markdown("**Founder's Intelligence Dashboard**")
    st.markdown("---")
    st.markdown("### 📁 Dataset")
    uploaded = st.file_uploader(
        "Upload survey CSV (optional)",
        type=["csv"],
        help="Must match the EmotionOS survey column schema.",
    )
    st.markdown("---")
    st.markdown("""
**Analytical Layers**
- 🏠 Home — KPI Overview
- 📊 Descriptive Analysis
- 🔍 Diagnostic Analysis
- 🤖 Predictive Models
- 🧩 Clustering
- 🔗 Association Rules
- 🚀 New Client Predictor
""")
    st.markdown("---")
    st.caption("© 2026 EmotionOS · Data-Driven GTM Engine")

# ── Load & cache data ─────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def get_data(file_bytes):
    import io
    if file_bytes is not None:
        return load_data(io.BytesIO(file_bytes))
    return load_data(None)

@st.cache_data(show_spinner="Preprocessing…")
def get_preprocessed(_df):
    return preprocess_data(_df)

# Read file bytes once so cache key is stable
file_bytes = uploaded.read() if uploaded is not None else None
raw_df = get_data(file_bytes)
proc_df, encoders, feature_cols = get_preprocessed(raw_df)

# Persist in session state for @st.cache_resource functions
st.session_state["proc_df"]      = proc_df
st.session_state["feature_cols"] = feature_cols
st.session_state["raw_df"]       = raw_df

# ── Tabs ──────────────────────────────────────────────────────
tabs = st.tabs([
    "🏠 Home",
    "📊 Descriptive",
    "🔍 Diagnostic",
    "🤖 Predictive",
    "🧩 Clustering",
    "🔗 Association Rules",
    "🚀 New Client Predictor",
])

with tabs[0]:
    render_home(raw_df)

with tabs[1]:
    render_descriptive(raw_df)

with tabs[2]:
    render_diagnostic(raw_df, proc_df)

with tabs[3]:
    render_predictive(proc_df, feature_cols, raw_df)

with tabs[4]:
    render_clustering(proc_df, raw_df, feature_cols)

with tabs[5]:
    render_arm(raw_df)

with tabs[6]:
    render_predictor(proc_df, feature_cols, raw_df, encoders)

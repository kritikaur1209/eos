# ============================================================
#  tab_home.py  —  Home: KPI cards + market snapshot
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def render_home(df: pd.DataFrame):
    st.markdown("# 🧠 EmotionOS — Founder's Intelligence Dashboard")
    st.markdown(
        "**Data-driven GTM strategy engine** — Descriptive · Diagnostic · "
        "Predictive · Prescriptive analysis for the EmotionOS market research survey."
    )
    st.markdown("---")

    # ── KPI Row ───────────────────────────────────────────────
    total = len(df)
    likely_mask = df["Q24_AdoptionLikelihood"].isin(["Likely","Very Likely"])
    likely_pct  = round(likely_mask.mean() * 100, 1)

    budget_series = pd.to_numeric(df["Q23_BudgetINR_Numeric"], errors="coerce").dropna()
    avg_budget    = budget_series.median()

    feat_all = (
        df["Q16_FeatureInterest"].dropna()
        .str.split("|").explode().str.strip()
        .value_counts()
    )
    top_feature = feat_all.idxmax() if not feat_all.empty else "N/A"
    top_feature_short = top_feature.split("(")[0].strip()

    crisis_pct = round(
        df["Q_CrisisHistory"].isin(
            ["Yes - major business impact","Yes - minor impact"]
        ).mean() * 100, 1
    )

    top_segment = df["Q2_OrgType"].value_counts().idxmax() \
        if "Q2_OrgType" in df.columns else "N/A"

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("👥 Respondents",        f"{total:,}")
    c2.metric("✅ Likely to Adopt",    f"{likely_pct}%")
    c3.metric("💰 Median Budget",      f"₹{avg_budget:,.0f}/mo")
    c4.metric("🏆 Top Feature Demand", top_feature_short)
    c5.metric("🔥 Had Brand Crisis",   f"{crisis_pct}%")
    c6.metric("📦 Largest Segment",    top_segment)

    st.markdown("---")

    # ── Row 1 ─────────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### 📊 Adoption Likelihood Distribution")
        order  = ["Very Likely","Likely","Neutral","Unlikely","Very Unlikely"]
        colors = ["#00c853","#69f0ae","#ffd740","#ff6e40","#ff1744"]
        counts = df["Q24_AdoptionLikelihood"].value_counts().reindex(order).fillna(0)
        fig = go.Figure(go.Bar(
            x=counts.index, y=counts.values,
            marker_color=colors,
            text=counts.values.astype(int), textposition="outside",
        ))
        fig.update_layout(
            template="plotly_dark", height=320,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            xaxis_title="Adoption Likelihood", yaxis_title="Respondents",
            margin=dict(t=20,b=20,l=10,r=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.markdown("### 🌍 Respondents by Region")
        rc = df["Q4_Region"].value_counts().reset_index()
        rc.columns = ["Region","Count"]
        fig2 = px.pie(
            rc, values="Count", names="Region",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            hole=0.45,
        )
        fig2.update_layout(
            template="plotly_dark", height=320,
            paper_bgcolor="#1e2140",
            margin=dict(t=20,b=20,l=10,r=10),
            legend=dict(font=dict(size=11)),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Row 2 ─────────────────────────────────────────────────
    col_c, col_d = st.columns(2)

    with col_c:
        st.markdown("### 🏢 Organisation Type Breakdown")
        ot = df["Q2_OrgType"].value_counts().reset_index()
        ot.columns = ["OrgType","Count"]
        fig3 = px.bar(
            ot, x="Count", y="OrgType", orientation="h",
            color="Count", color_continuous_scale="Viridis", text="Count",
        )
        fig3.update_traces(textposition="outside")
        fig3.update_layout(
            template="plotly_dark", height=340,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            yaxis=dict(categoryorder="total ascending"),
            coloraxis_showscale=False, margin=dict(t=20,b=20,l=10,r=80),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col_d:
        st.markdown("### 💸 Monthly Budget Distribution (INR)")
        budgets = budget_series[budget_series <= 400000]
        fig4 = px.histogram(
            budgets, nbins=50,
            color_discrete_sequence=["#7c4dff"],
            labels={"value":"Budget (INR/month)","count":"Count"},
        )
        fig4.add_vline(
            x=budget_series.median(), line_dash="dash", line_color="#ffd740",
            annotation_text=f"Median ₹{budget_series.median():,.0f}",
            annotation_font_color="#ffd740",
        )
        fig4.update_layout(
            template="plotly_dark", height=340,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            xaxis_title="Budget (INR/mo)", yaxis_title="Count",
            showlegend=False, margin=dict(t=20,b=20,l=10,r=10),
        )
        st.plotly_chart(fig4, use_container_width=True)

    # ── Row 3 ─────────────────────────────────────────────────
    col_e, col_f = st.columns(2)

    with col_e:
        st.markdown("### 🚀 Tech Adoption Profile")
        tap = df["Q_TechAdoptionProfile"].value_counts().reset_index()
        tap.columns = ["Profile","Count"]
        short_map = {
            "Innovator - adopt cutting-edge early":                  "Innovator",
            "Early Adopter - adopt after seeing competitor success": "Early Adopter",
            "Early Majority - adopt proven solutions":               "Early Majority",
            "Late Majority - wait for industry standard":            "Late Majority",
            "Laggard - move only when forced":                       "Laggard",
        }
        tap["Short"] = tap["Profile"].map(short_map).fillna(tap["Profile"])
        fig5 = px.bar(
            tap, x="Count", y="Short", orientation="h",
            color="Count", color_continuous_scale="Blues", text="Count",
        )
        fig5.update_traces(textposition="outside")
        fig5.update_layout(
            template="plotly_dark", height=320,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            yaxis=dict(categoryorder="total ascending"),
            coloraxis_showscale=False, margin=dict(t=20,b=20,l=10,r=80),
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col_f:
        st.markdown("### 📡 Top Data Sources Currently Used")
        ds = (
            df["Q7_DataSources"].dropna()
            .str.split("|").explode().str.strip()
            .value_counts().head(8).reset_index()
        )
        ds.columns = ["Source","Count"]
        fig6 = px.bar(
            ds, x="Count", y="Source", orientation="h",
            color="Count", color_continuous_scale="Tealgrn", text="Count",
        )
        fig6.update_traces(textposition="outside")
        fig6.update_layout(
            template="plotly_dark", height=320,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            yaxis=dict(categoryorder="total ascending"),
            coloraxis_showscale=False, margin=dict(t=20,b=20,l=10,r=80),
        )
        st.plotly_chart(fig6, use_container_width=True)

    # ── Info footer ───────────────────────────────────────────
    st.markdown("---")
    st.info(
        "💡 **How to use this dashboard:** Navigate the tabs above — "
        "**Descriptive** for market composition · **Diagnostic** to understand WHY brands adopt · "
        "**Predictive** to score leads · **Clustering** for customer tribes · "
        "**Association Rules** for feature bundle insights · "
        "**New Client Predictor** to score any prospect and get a sales strategy card."
    )

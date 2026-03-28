# ============================================================
#  tab_descriptive.py  —  Descriptive Analysis
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def render_descriptive(df: pd.DataFrame):
    st.markdown("# 📊 Descriptive Analysis")
    st.markdown(
        "Understand the composition of your market — who responded, "
        "what they care about, and how the landscape is structured."
    )
    st.markdown("---")

    # ── 1. Market Composition ────────────────────────────────
    st.markdown("## 🏢 Market Composition")
    c1, c2 = st.columns(2)

    with c1:
        size_order = ["Solo/Freelancer","2-10","11-50","51-200","201-1000","1000+"]
        sc = df["Q3_OrgSize"].value_counts().reindex(size_order).fillna(0)
        fig = px.bar(
            x=sc.values, y=sc.index, orientation="h",
            labels={"x":"Count","y":"Org Size"},
            color=sc.values, color_continuous_scale="Blues",
            title="Organisation Size Distribution", text=sc.values.astype(int),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            template="plotly_dark", height=320,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10,r=80),
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        rev_order = [
            "Under 50L/<60K","50L-2Cr/60K-240K","2Cr-10Cr/240K-1.2M",
            "10Cr-100Cr/1.2M-12M","Above 100Cr/12M+",
        ]
        rv = df["Q5_AnnualRevenue"].value_counts().reindex(rev_order).fillna(0)
        fig2 = px.pie(
            values=rv.values,
            names=["<50L","50L–2Cr","2Cr–10Cr","10–100Cr",">100Cr"],
            title="Annual Revenue Distribution", hole=0.4,
            color_discrete_sequence=px.colors.sequential.Plasma_r,
        )
        fig2.update_layout(
            template="plotly_dark", height=320,
            paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── 2. EI Maturity ────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🧠 Emotional Intelligence Maturity by Segment")

    ei_raw = pd.to_numeric(df["Q12_EmotionalInsightRating"], errors="coerce")
    ei_by_org = (
        df.assign(EI=ei_raw)
        .groupby("Q2_OrgType")["EI"]
        .mean().dropna()
        .sort_values(ascending=True)
        .reset_index()
    )
    ei_by_org.columns = ["OrgType","Avg EI Rating"]
    fig3 = px.bar(
        ei_by_org, x="Avg EI Rating", y="OrgType", orientation="h",
        color="Avg EI Rating", color_continuous_scale="RdYlGn",
        title="Average Self-Rated EI Capability by Org Type (1=Low, 5=High)",
        text=ei_by_org["Avg EI Rating"].round(2),
    )
    fig3.update_traces(textposition="outside")
    fig3.update_layout(
        template="plotly_dark", height=340,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        margin=dict(t=40,b=10,r=80), coloraxis_showscale=False,
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── 3. Feature Demand Heatmap ─────────────────────────────
    st.markdown("---")
    st.markdown("## 🔥 Feature Demand Heatmap by Org Type")

    features = [
        "Emotional Brand Score",
        "Omnichannel Sentiment Dashboard",
        "Predictive Mood",
        "Campaign Emotion Optimizer",
        "Emotional Customer Segmentation",
    ]
    feat_labels = ["EBS","Sentiment Dashboard","Crisis Alerts",
                   "Campaign Optimizer","Customer Segmentation"]
    org_types = df["Q2_OrgType"].value_counts().index.tolist()

    heat_data = []
    for org in org_types:
        sub = df[df["Q2_OrgType"] == org]
        row = []
        for feat in features:
            pct = (
                sub["Q16_FeatureInterest"].dropna()
                .str.contains(feat, regex=False).mean() * 100
            )
            row.append(round(pct, 1))
        heat_data.append(row)

    fig4 = px.imshow(
        heat_data, x=feat_labels, y=org_types,
        color_continuous_scale="Viridis", aspect="auto",
        title="Feature Interest % by Org Type", text_auto=".1f",
        labels=dict(color="Interest %"),
    )
    fig4.update_layout(
        template="plotly_dark", height=400,
        paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig4, use_container_width=True)

    # ── 4. Budget by Segment ──────────────────────────────────
    st.markdown("---")
    st.markdown("## 💰 Budget by Segment")
    c3, c4 = st.columns(2)

    budget_num = pd.to_numeric(df["Q23_BudgetINR_Numeric"], errors="coerce")

    with c3:
        bo = (
            df.assign(Budget=budget_num)
            .groupby("Q2_OrgType")["Budget"]
            .median().dropna()
            .sort_values(ascending=False).reset_index()
        )
        bo.columns = ["OrgType","Median Budget"]
        fig5 = px.bar(
            bo, x="Median Budget", y="OrgType", orientation="h",
            color="Median Budget", color_continuous_scale="Teal",
            title="Median Monthly Budget by Org Type",
            text=bo["Median Budget"].apply(lambda x: f"₹{x:,.0f}"),
        )
        fig5.update_traces(textposition="outside")
        fig5.update_layout(
            template="plotly_dark", height=340,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10,r=120),
        )
        st.plotly_chart(fig5, use_container_width=True)

    with c4:
        br = (
            df.assign(Budget=budget_num)
            .groupby("Q4_Region")["Budget"]
            .median().dropna()
            .sort_values(ascending=False).reset_index()
        )
        br.columns = ["Region","Median Budget"]
        fig6 = px.bar(
            br, x="Median Budget", y="Region", orientation="h",
            color="Median Budget", color_continuous_scale="Sunset",
            title="Median Monthly Budget by Region",
            text=br["Median Budget"].apply(lambda x: f"₹{x:,.0f}"),
        )
        fig6.update_traces(textposition="outside")
        fig6.update_layout(
            template="plotly_dark", height=340,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10,r=120),
        )
        st.plotly_chart(fig6, use_container_width=True)

    # ── 5. Crisis + Challenges ────────────────────────────────
    st.markdown("---")
    st.markdown("## 🚨 Crisis Exposure & Top Pain Points")
    c5, c6 = st.columns(2)

    with c5:
        ch = df["Q_CrisisHistory"].value_counts().reset_index()
        ch.columns = ["Crisis History","Count"]
        fig7 = px.pie(
            ch, values="Count", names="Crisis History",
            title="Brand Crisis History", hole=0.4,
            color_discrete_sequence=["#ff1744","#ff6e40","#ffd740","#00e676"],
        )
        fig7.update_layout(
            template="plotly_dark", height=320,
            paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
        )
        st.plotly_chart(fig7, use_container_width=True)

    with c6:
        ch2 = (
            df["Q13_MarketingChallenges"].dropna()
            .str.split("|").explode().str.strip()
            .value_counts().head(8).reset_index()
        )
        ch2.columns = ["Challenge","Count"]
        ch2["Short"] = ch2["Challenge"].str[:38] + "…"
        fig8 = px.bar(
            ch2, x="Count", y="Short", orientation="h",
            color="Count", color_continuous_scale="Reds",
            title="Top Marketing Challenges (Multi-select)", text="Count",
        )
        fig8.update_traces(textposition="outside")
        fig8.update_layout(
            template="plotly_dark", height=320,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10,r=80),
        )
        st.plotly_chart(fig8, use_container_width=True)

    # ── 6. Analytics tools treemap ────────────────────────────
    st.markdown("---")
    st.markdown("## 🛠️ Current Analytics Tool Landscape")
    tools = (
        df["Q8_AnalyticsTools"].dropna()
        .str.split("|").explode().str.strip()
        .value_counts().reset_index()
    )
    tools.columns = ["Tool","Count"]
    fig9 = px.treemap(
        tools, path=["Tool"], values="Count",
        color="Count", color_continuous_scale="Blues",
        title="Analytics Tools in Use (Treemap by Volume)",
    )
    fig9.update_layout(
        template="plotly_dark", height=380,
        paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig9, use_container_width=True)

    # ── 7. Pricing preferences ────────────────────────────────
    st.markdown("---")
    st.markdown("## 💳 Pricing Preferences")
    c7, c8 = st.columns(2)

    with c7:
        pm = df["Q22_PreferredPricingModel"].value_counts().reset_index()
        pm.columns = ["Model","Count"]
        fig10 = px.bar(
            pm, x="Count", y="Model", orientation="h",
            color="Count", color_continuous_scale="Purples",
            title="Preferred Pricing Model", text="Count",
        )
        fig10.update_traces(textposition="outside")
        fig10.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10,r=80),
        )
        st.plotly_chart(fig10, use_container_width=True)

    with c8:
        spend_order = [
            "Zero - no tools","1K-10K/month","10K-50K/month",
            "50K-2L/month","Above 2L/month",
        ]
        sp = df["Q21_CurrentSaaSSpend"].value_counts().reindex(spend_order).fillna(0)
        fig11 = px.bar(
            x=sp.index, y=sp.values,
            labels={"x":"Current SaaS Spend","y":"Count"},
            color=sp.values, color_continuous_scale="Oranges",
            title="Current Monthly SaaS Spend", text=sp.values.astype(int),
        )
        fig11.update_traces(textposition="outside")
        fig11.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False, margin=dict(t=40,b=10),
        )
        st.plotly_chart(fig11, use_container_width=True)

    # ── Raw data viewer ───────────────────────────────────────
    st.markdown("---")
    with st.expander("📋 View Raw Dataset (first 100 rows)"):
        st.dataframe(df.head(100), use_container_width=True)
        st.caption(f"Full dataset: {len(df):,} rows × {len(df.columns)} columns")

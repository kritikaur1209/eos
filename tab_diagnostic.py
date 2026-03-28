# ============================================================
#  tab_diagnostic.py  —  Diagnostic Analysis
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

ADOPTION_ORDER  = ["Very Likely","Likely","Neutral","Unlikely","Very Unlikely"]
ADOPTION_COLORS = {
    "Very Likely":"#00c853","Likely":"#69f0ae",
    "Neutral":"#ffd740","Unlikely":"#ff6e40","Very Unlikely":"#ff1744",
}


def render_diagnostic(df: pd.DataFrame, proc_df: pd.DataFrame):
    st.markdown("# 🔍 Diagnostic Analysis")
    st.markdown(
        "Understand **WHY** brands lean toward or away from EmotionOS — "
        "find the levers that drive adoption."
    )
    st.markdown("---")

    # ── 1. Adoption Driver Correlation ────────────────────────
    st.markdown("## 📈 Adoption Driver Correlation")
    st.markdown(
        "Pearson correlation of numeric features against the composite "
        "adoption score. Positive = more likely to adopt."
    )

    num_cols = [
        "Q12_EmotionalInsightRating","Q_EmotionalDataImportance",
        "Q_BrandVsRevenuePriority","Q_DataDrivenDecisionPct",
        "Q_AnnualCampaigns","Q_CurrentToolSatisfaction","Adoption_Score_Raw",
    ]
    avail = [c for c in num_cols if c in df.columns]
    corr_src = df[avail].apply(pd.to_numeric, errors="coerce").dropna()

    if "Adoption_Score_Raw" in corr_src.columns:
        corrs = (
            corr_src.corr()["Adoption_Score_Raw"]
            .drop("Adoption_Score_Raw")
            .sort_values()
        )
        label_map = {
            "Q12_EmotionalInsightRating": "EI Self-Rating",
            "Q_EmotionalDataImportance":  "Emotional Data Importance",
            "Q_BrandVsRevenuePriority":   "Brand vs Revenue Priority",
            "Q_DataDrivenDecisionPct":    "Data-Driven Decision %",
            "Q_AnnualCampaigns":          "Annual Campaigns",
            "Q_CurrentToolSatisfaction":  "Current Tool Satisfaction",
        }
        cp = pd.DataFrame({
            "Feature":     [label_map.get(i,i) for i in corrs.index],
            "Correlation": corrs.values,
            "Color":       ["#ff6e40" if v < 0 else "#69f0ae" for v in corrs.values],
        })
        fig = px.bar(
            cp, x="Correlation", y="Feature", orientation="h",
            color="Color", color_discrete_map="identity",
            title="Pearson Correlation with Adoption Score",
        )
        fig.add_vline(x=0, line_dash="dash", line_color="white")
        fig.update_layout(
            template="plotly_dark", height=340,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            showlegend=False, margin=dict(t=40,b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── 2. Barrier Drill-Down ─────────────────────────────────
    st.markdown("---")
    st.markdown("## 🚧 Why Brands Won't Adopt — Barrier Analysis")

    unlikely = df[df["Q24_AdoptionLikelihood"].isin(["Unlikely","Very Unlikely"])]
    if len(unlikely) > 0:
        col_a, col_b = st.columns(2)
        with col_a:
            bar = (
                unlikely["Q_InternalBarrier"]
                .value_counts(normalize=True).mul(100).round(1).reset_index()
            )
            bar.columns = ["Barrier","Pct"]
            fig2 = px.bar(
                bar, x="Pct", y="Barrier", orientation="h",
                color="Pct", color_continuous_scale="Reds",
                title=f"Internal Barriers (N={len(unlikely):,} non-adopters)",
                text=bar["Pct"].apply(lambda x: f"{x:.1f}%"),
            )
            fig2.update_traces(textposition="outside")
            fig2.update_layout(
                template="plotly_dark", height=340,
                plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
                coloraxis_showscale=False, margin=dict(t=40,b=10,r=80),
            )
            st.plotly_chart(fig2, use_container_width=True)

        with col_b:
            blk = (
                unlikely["Q_AdoptionBlockers"].dropna()
                .str.split("|").explode().str.strip()
                .value_counts(normalize=True).mul(100).round(1)
                .head(7).reset_index()
            )
            blk.columns = ["Blocker","Pct"]
            fig3 = px.pie(
                blk, values="Pct", names="Blocker",
                title="Specific Adoption Blockers (non-adopters)", hole=0.35,
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig3.update_layout(
                template="plotly_dark", height=340,
                paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
            )
            st.plotly_chart(fig3, use_container_width=True)

    # ── 3. Segment Comparator ─────────────────────────────────
    st.markdown("---")
    st.markdown("## 🔄 Segment Comparator")
    st.markdown("Pick any two segments and compare them head-to-head.")

    seg_col = st.selectbox("Compare by:", [
        "Q2_OrgType","Q4_Region","Q3_OrgSize","Q_TechAdoptionProfile",
    ], format_func=lambda x: {
        "Q2_OrgType":"Organisation Type","Q4_Region":"Region",
        "Q3_OrgSize":"Org Size","Q_TechAdoptionProfile":"Tech Adoption Profile",
    }.get(x,x))

    opts = sorted(df[seg_col].dropna().unique().tolist())
    cs1, cs2 = st.columns(2)
    s1 = cs1.selectbox("Segment A", opts, index=0, key="seg_a")
    s2 = cs2.selectbox("Segment B", opts, index=min(1,len(opts)-1), key="seg_b")

    metrics = {
        "Avg EI Rating":        "Q12_EmotionalInsightRating",
        "Data-Driven %":        "Q_DataDrivenDecisionPct",
        "Avg Budget (INR)":     "Q23_BudgetINR_Numeric",
        "Annual Campaigns":     "Q_AnnualCampaigns",
        "EI Data Importance":   "Q_EmotionalDataImportance",
        "Brand Priority":       "Q_BrandVsRevenuePriority",
    }
    d1, d2 = df[df[seg_col]==s1], df[df[seg_col]==s2]
    rows = []
    for label, col in metrics.items():
        if col in df.columns:
            v1 = pd.to_numeric(d1[col], errors="coerce").median()
            v2 = pd.to_numeric(d2[col], errors="coerce").median()
            rows.append({"Metric":label, s1:round(v1,2), s2:round(v2,2)})
    cmp = pd.DataFrame(rows)

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(name=s1, x=cmp["Metric"], y=cmp[s1], marker_color="#7c4dff"))
    fig4.add_trace(go.Bar(name=s2, x=cmp["Metric"], y=cmp[s2], marker_color="#00b0ff"))
    fig4.update_layout(
        barmode="group", template="plotly_dark", height=360,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        title=f"{s1} vs {s2}", margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig4, use_container_width=True)

    cp1, cp2 = st.columns(2)
    for sub_seg, col_obj in [(s1,cp1),(s2,cp2)]:
        sub = df[df[seg_col]==sub_seg]["Q24_AdoptionLikelihood"].value_counts()
        sub = sub.reindex(ADOPTION_ORDER).fillna(0)
        fig_s = px.pie(
            values=sub.values, names=sub.index,
            title=f"Adoption — {sub_seg[:28]}",
            color=sub.index, color_discrete_map=ADOPTION_COLORS, hole=0.35,
        )
        fig_s.update_layout(
            template="plotly_dark", height=280,
            paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
        )
        col_obj.plotly_chart(fig_s, use_container_width=True)

    # ── 4. EI Gap Analysis ────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🎯 Emotional Intelligence Gap Analysis")
    st.markdown(
        "Do brands with **moderate EI** feel the gap most acutely? "
        "The hypothesis: low EI = unaware of need; medium EI = most aware of gap; "
        "high EI = may already have solutions."
    )

    ei_raw = pd.to_numeric(df["Q12_EmotionalInsightRating"], errors="coerce")
    ei_rounded = ei_raw.round(0)
    ei_ad = (
        df.assign(EI=ei_rounded)
        .groupby("EI")["Q24_AdoptionLikelihood"]
        .apply(lambda x: x.isin(["Likely","Very Likely"]).mean() * 100)
        .reset_index()
    )
    ei_ad.columns = ["EI Rating","% Likely/Very Likely"]
    ei_ad = ei_ad[ei_ad["EI Rating"].between(1,5)]

    fig5 = px.line(
        ei_ad, x="EI Rating", y="% Likely/Very Likely",
        markers=True, title="Adoption Likelihood % by Self-Rated EI Capability",
        color_discrete_sequence=["#ffd740"],
    )
    fig5.update_traces(line_width=3, marker_size=10)
    fig5.update_layout(
        template="plotly_dark", height=320,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        xaxis=dict(tickmode="linear", dtick=1),
        margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig5, use_container_width=True)

    # ── 5. Crisis → Adoption Pipeline ────────────────────────
    st.markdown("---")
    st.markdown("## 🔥 Crisis History → Adoption Likelihood Pipeline")

    ca = df.groupby(
        ["Q_CrisisHistory","Q24_AdoptionLikelihood"]
    ).size().reset_index(name="Count")

    crisis_order = [
        "No - never","No - but came close",
        "Yes - minor impact","Yes - major business impact",
    ]
    ca["Q_CrisisHistory"] = pd.Categorical(
        ca["Q_CrisisHistory"], categories=crisis_order, ordered=True
    )
    ca = ca.sort_values("Q_CrisisHistory")

    fig6 = px.bar(
        ca, x="Q_CrisisHistory", y="Count",
        color="Q24_AdoptionLikelihood",
        barmode="stack",
        color_discrete_map=ADOPTION_COLORS,
        title="Adoption Likelihood Stacked by Crisis History",
        labels={"Q_CrisisHistory":"Crisis History","Count":"Respondents"},
        category_orders={"Q24_AdoptionLikelihood": ADOPTION_ORDER},
    )
    fig6.update_layout(
        template="plotly_dark", height=360,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        legend_title="Adoption", margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig6, use_container_width=True)

    # ── 6. Tech Profile vs Budget ─────────────────────────────
    st.markdown("---")
    st.markdown("## 💡 Tech Adoption Profile vs Willingness to Pay")

    budget_num = pd.to_numeric(df["Q23_BudgetINR_Numeric"], errors="coerce")
    tb = (
        df.assign(Budget=budget_num)
        .groupby("Q_TechAdoptionProfile")["Budget"]
        .median().dropna().reset_index()
    )
    tb.columns = ["Profile","Median Budget (INR)"]
    short_map = {
        "Innovator - adopt cutting-edge early":                  "Innovator",
        "Early Adopter - adopt after seeing competitor success": "Early Adopter",
        "Early Majority - adopt proven solutions":               "Early Majority",
        "Late Majority - wait for industry standard":            "Late Majority",
        "Laggard - move only when forced":                       "Laggard",
    }
    tb["Short"] = tb["Profile"].map(short_map).fillna(tb["Profile"])
    tb = tb.sort_values("Median Budget (INR)", ascending=False)

    fig7 = px.bar(
        tb, x="Short", y="Median Budget (INR)",
        color="Median Budget (INR)", color_continuous_scale="Tealgrn",
        title="Median Budget by Technology Adoption Profile",
        text=tb["Median Budget (INR)"].apply(lambda x: f"₹{x:,.0f}"),
    )
    fig7.update_traces(textposition="outside")
    fig7.update_layout(
        template="plotly_dark", height=320,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        coloraxis_showscale=False, margin=dict(t=40,b=10),
    )
    st.plotly_chart(fig7, use_container_width=True)

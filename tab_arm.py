# ============================================================
#  tab_arm.py  —  Association Rule Mining (Apriori)
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

try:
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing     import TransactionEncoder
    MLXTEND_OK = True
except ImportError:
    MLXTEND_OK = False


# ── Helpers ───────────────────────────────────────────────────
def _parse_pipe(series: pd.Series) -> list:
    return (
        series.dropna()
        .str.split("|")
        .apply(lambda x: [i.strip() for i in x if i.strip()])
        .tolist()
    )


def _run_arm(transactions: list, min_sup: float,
             min_conf: float, min_lift: float) -> pd.DataFrame:
    if not MLXTEND_OK or not transactions:
        return pd.DataFrame()
    te    = TransactionEncoder()
    arr   = te.fit_transform(transactions)
    enc   = pd.DataFrame(arr, columns=te.columns_)
    freq  = apriori(enc, min_support=min_sup,
                    use_colnames=True, low_memory=True)
    if freq.empty:
        return pd.DataFrame()
    rules = association_rules(freq, metric="lift", min_threshold=min_lift)
    rules = rules[rules["confidence"] >= min_conf].copy()
    rules["antecedents"] = rules["antecedents"].apply(
        lambda x: ", ".join(sorted(x)))
    rules["consequents"] = rules["consequents"].apply(
        lambda x: ", ".join(sorted(x)))
    return rules.sort_values("lift", ascending=False).reset_index(drop=True)


def _scatter(rules: pd.DataFrame, title: str):
    if rules.empty:
        st.warning("No rules at current thresholds — try lowering them.")
        return
    top = rules.head(30).copy()
    fig = px.scatter(
        top, x="support", y="confidence", size="lift", color="lift",
        hover_data=["antecedents","consequents","lift","confidence","support"],
        color_continuous_scale="Viridis",
        labels={"support":"Support","confidence":"Confidence","lift":"Lift"},
        title=title, size_max=28,
    )
    fig.update_layout(
        template="plotly_dark", height=420,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        margin=dict(t=40,b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


def _table(rules: pd.DataFrame, n: int = 25):
    if rules.empty:
        return
    show = rules.head(n)[[
        "antecedents","consequents","support","confidence","lift",
        "leverage","conviction",
    ]].copy()
    show.columns = ["Antecedents","Consequents","Support",
                    "Confidence","Lift","Leverage","Conviction"]
    for c in ["Support","Confidence","Lift","Leverage","Conviction"]:
        show[c] = show[c].round(4)
    st.dataframe(show, use_container_width=True, hide_index=True)


def _plain(row) -> str:
    return (
        f"Brands interested in **{row['antecedents']}** "
        f"also tend to want **{row['consequents']}** "
        f"(Conf: {row['confidence']:.0%} · Lift: {row['lift']:.2f}×)"
    )


def render_arm(df: pd.DataFrame):
    st.markdown("# 🔗 Association Rule Mining")
    st.markdown(
        "Discover hidden co-occurrence patterns — "
        "**what brands want together**, **which pain points map to which features**, "
        "and **how data sources connect to channel preferences**."
    )

    if not MLXTEND_OK:
        st.error(
            "⚠️ `mlxtend` not found. "
            "Ensure `mlxtend==0.23.1` is in requirements.txt and redeploy."
        )
        return

    st.markdown("---")

    # ── Threshold controls ────────────────────────────────────
    with st.expander("⚙️ ARM Thresholds", expanded=True):
        t1, t2, t3 = st.columns(3)
        min_sup  = t1.slider("Min Support",    0.05, 0.50, 0.15, 0.01)
        min_conf = t2.slider("Min Confidence", 0.30, 0.95, 0.55, 0.05)
        min_lift = t3.slider("Min Lift",        1.0,  5.0,  1.2, 0.1)

    st.info(
        f"**Support ≥ {min_sup:.2f}** — how often itemset appears in data  \n"
        f"**Confidence ≥ {min_conf:.2f}** — given antecedent, probability of consequent  \n"
        f"**Lift ≥ {min_lift:.1f}** — strength above random chance (>1 = positive)"
    )

    tab_a, tab_b, tab_c = st.tabs([
        "🔷 Feature Bundle Mining",
        "⚡ Pain Point → Feature",
        "📡 Data Source → Channel",
    ])

    # ══════════════════════════════════════════════════════════
    #  A — Feature Bundle Mining
    # ══════════════════════════════════════════════════════════
    with tab_a:
        st.markdown("## 🔷 Feature Bundle Mining")
        st.markdown(
            "Which EmotionOS **features are always selected together**? "
            "Use this to design pricing tiers and feature bundles."
        )
        txns_a = _parse_pipe(df["Q16_FeatureInterest"])
        with st.spinner("Mining feature bundles…"):
            rules_a = _run_arm(txns_a, min_sup, min_conf, min_lift)

        if not rules_a.empty:
            st.success(f"**{len(rules_a)} rules found.**")
            _scatter(rules_a, "Feature Co-occurrence (bubble size = Lift)")
            _table(rules_a)

            st.markdown("### 💬 Top 10 Rules in Plain English")
            for _, row in rules_a.head(10).iterrows():
                st.markdown(f"- {_plain(row)}")

            # Lift heatmap
            st.markdown("### 🌡️ Feature Pair Lift Heatmap")
            feats  = [
                "Emotional Brand Score",
                "Omnichannel Sentiment",
                "Predictive Mood",
                "Campaign Emotion Optimizer",
                "Emotional Customer Segmentation",
            ]
            labels = ["EBS","Sent. Dash","Crisis Alerts",
                      "Campaign Opt","Segmentation"]
            mat = np.ones((len(feats),len(feats)))
            for _, row in rules_a.iterrows():
                for fi,fn in enumerate(feats):
                    if fn in row["antecedents"]:
                        for gi,gn in enumerate(feats):
                            if gn in row["consequents"] and fi!=gi:
                                mat[fi,gi] = max(mat[fi,gi], row["lift"])
            fig_hm = px.imshow(
                mat, x=labels, y=labels,
                color_continuous_scale="Oranges",
                title="Feature Lift Heatmap",
                text_auto=".2f", aspect="equal",
            )
            fig_hm.update_layout(
                template="plotly_dark", height=360,
                paper_bgcolor="#1e2140", margin=dict(t=40,b=10),
            )
            st.plotly_chart(fig_hm, use_container_width=True)
        else:
            st.warning("No rules at these thresholds. Try lowering Support or Lift.")

    # ══════════════════════════════════════════════════════════
    #  B — Pain Point → Feature
    # ══════════════════════════════════════════════════════════
    with tab_b:
        st.markdown("## ⚡ Pain Point → Feature Mapping")
        st.markdown(
            "Do brands citing specific **pain points** systematically want "
            "specific **features**? Validates messaging alignment."
        )
        txns_b = []
        for _, r in df[["Q13_MarketingChallenges","Q16_FeatureInterest"]].iterrows():
            items = []
            if pd.notna(r["Q13_MarketingChallenges"]):
                items += ["PAIN:" + i.strip()
                          for i in r["Q13_MarketingChallenges"].split("|")
                          if i.strip()]
            if pd.notna(r["Q16_FeatureInterest"]):
                items += ["FEAT:" + i.strip()
                          for i in r["Q16_FeatureInterest"].split("|")
                          if i.strip()]
            if items:
                txns_b.append(items)

        with st.spinner("Mining pain→feature rules…"):
            rules_b = _run_arm(txns_b, min_sup*0.8, min_conf*0.85, min_lift)

        if not rules_b.empty:
            pf = rules_b[
                rules_b["antecedents"].str.startswith("PAIN:") &
                rules_b["consequents"].str.startswith("FEAT:")
            ].copy()
            pf["antecedents"] = pf["antecedents"].str.replace("PAIN:","",regex=False)
            pf["consequents"] = pf["consequents"].str.replace("FEAT:","",regex=False)

            if not pf.empty:
                st.success(f"**{len(pf)} pain→feature rules found.**")
                _scatter(pf, "Pain Point → Feature (Support vs Confidence)")
                _table(pf)
                st.markdown("### 💬 Top 10 Rules in Plain English")
                for _, row in pf.head(10).iterrows():
                    st.markdown(f"- {_plain(row)}")
            else:
                st.info("No direct PAIN→FEAT rules found. Lower thresholds.")
        else:
            st.warning("No rules found. Lower thresholds.")

    # ══════════════════════════════════════════════════════════
    #  C — Data Source → Channel
    # ══════════════════════════════════════════════════════════
    with tab_c:
        st.markdown("## 📡 Data Source → Channel Preference")
        st.markdown(
            "Do brands using certain **existing data sources** also prefer "
            "specific **monitoring channels**? Shapes the integration roadmap."
        )
        txns_c = []
        for _, r in df[["Q7_DataSources","Q17_PreferredChannels"]].iterrows():
            items = []
            if pd.notna(r["Q7_DataSources"]):
                items += ["SRC:"+i.strip()
                          for i in r["Q7_DataSources"].split("|") if i.strip()]
            if pd.notna(r["Q17_PreferredChannels"]):
                items += ["CHAN:"+i.strip()
                          for i in r["Q17_PreferredChannels"].split("|") if i.strip()]
            if items:
                txns_c.append(items)

        with st.spinner("Mining source→channel rules…"):
            rules_c = _run_arm(txns_c, min_sup*0.8, min_conf*0.85, min_lift)

        if not rules_c.empty:
            sc = rules_c[
                rules_c["antecedents"].str.startswith("SRC:") &
                rules_c["consequents"].str.startswith("CHAN:")
            ].copy()
            sc["antecedents"] = sc["antecedents"].str.replace("SRC:","",regex=False)
            sc["consequents"] = sc["consequents"].str.replace("CHAN:","",regex=False)

            if not sc.empty:
                st.success(f"**{len(sc)} source→channel rules found.**")
                _scatter(sc, "Data Source → Channel (Support vs Confidence)")
                _table(sc)
                st.markdown("### 💬 Top 10 Rules in Plain English")
                for _, row in sc.head(10).iterrows():
                    st.markdown(f"- {_plain(row)}")

                st.markdown("### 📊 Most Frequently Implied Channels")
                cf = (
                    sc["consequents"].str.split(", ").explode().str.strip()
                    .value_counts().head(10).reset_index()
                )
                cf.columns = ["Channel","Rule Count"]
                fig_cf = px.bar(
                    cf, x="Rule Count", y="Channel", orientation="h",
                    color="Rule Count", color_continuous_scale="Blues",
                    title="Channels Most Implied by Source Usage", text="Rule Count",
                )
                fig_cf.update_traces(textposition="outside")
                fig_cf.update_layout(
                    template="plotly_dark", height=340,
                    plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
                    coloraxis_showscale=False, margin=dict(t=40,b=10,r=80),
                )
                st.plotly_chart(fig_cf, use_container_width=True)
            else:
                st.info("No direct SRC→CHAN rules found. Lower thresholds.")
        else:
            st.warning("No rules found. Lower thresholds.")

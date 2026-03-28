# ============================================================
#  tab_clustering.py  —  K-Means + PCA Visualisation
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.cluster       import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics       import silhouette_score
from sklearn.impute        import SimpleImputer

CLUSTER_FEATURES = [
    "Q3_OrgSize_enc","Q5_AnnualRevenue_enc","Q6_MarketingBudget_enc",
    "Q11_EIAwareness_enc","Q12_EmotionalInsightRating",
    "Q_TechAdoptionProfile_enc","Q_AITrustLevel_enc",
    "Q_EmotionalDataImportance","Q_BrandVsRevenuePriority",
    "Q_AnalyticsReviewFrequency_enc","Q_AnalyticsTeamSize_enc",
    "Q_DataDrivenDecisionPct","Q_CrisisHistory_enc",
    "Q_TeamDataLiteracy_enc","Q23_BudgetINR_Numeric",
    "Q_StakeholderCount_enc","Q_DataPrivacyConcern_enc",
]

PERSONAS = {
    0: ("🔴 Crisis-Burnt Believers",
        "High crisis history · High urgency · Moderate budget",
        "Lead with Crisis Alerts + EBS. Emphasise fast ROI from reputation recovery."),
    1: ("🟠 Data-Forward Scalers",
        "High data literacy · Strong AI trust · Enterprise budgets",
        "Full platform pitch. Offer annual enterprise plan + dedicated CSM."),
    2: ("🟡 Curious but Cautious",
        "Moderate awareness · Mid budget · ROI-sensitive",
        "Share case studies + free brand audit. Starter plan with upgrade path."),
    3: ("🟢 Digitally Aware Late Majority",
        "Low tech adoption · Price-sensitive · Long decision cycle",
        "Freemium entry point. Focus on ease-of-use + integration messaging."),
    4: ("🔵 Agency Amplifiers",
        "Agency type · White-label interest · High campaign volume",
        "White-label partnership offer. Volume pricing + co-marketing materials."),
    5: ("🟣 Silent Loyalists",
        "High trust · Low expression · Steady spend · Low churn",
        "Loyalty programme + exclusive beta features. Upsell Segmentation Engine."),
}


@st.cache_data(show_spinner="Computing elbow & silhouette…")
def _elbow(_proc_df, _feature_cols):
    avail = [c for c in CLUSTER_FEATURES if c in _proc_df.columns]
    X = _proc_df[avail].copy()
    imp = SimpleImputer(strategy="median")
    Xs  = StandardScaler().fit_transform(imp.fit_transform(X))
    ins, sils = [], []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        lbl = km.fit_predict(Xs)
        ins.append(km.inertia_)
        sils.append(silhouette_score(Xs, lbl, sample_size=500, random_state=42))
    return list(range(2,11)), ins, sils


@st.cache_data(show_spinner="Running K-Means…")
def _cluster(_proc_df, _feature_cols, k):
    avail = [c for c in CLUSTER_FEATURES if c in _proc_df.columns]
    X = _proc_df[avail].copy()
    imp    = SimpleImputer(strategy="median")
    Ximp   = imp.fit_transform(X)
    scaler = StandardScaler()
    Xs     = scaler.fit_transform(Ximp)
    km     = KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42)
    labels = km.fit_predict(Xs)
    pca    = PCA(n_components=2, random_state=42)
    X2d    = pca.fit_transform(Xs)
    return labels, X2d, km, scaler, imp, avail


def render_clustering(proc_df: pd.DataFrame,
                      raw_df: pd.DataFrame,
                      feature_cols: list):

    st.markdown("# 🧩 Customer Clustering")
    st.markdown(
        "Discover **natural customer tribes** — beyond org-type labels, "
        "based on mindset, behaviour, and budget."
    )
    st.markdown("---")

    # ── Elbow / Silhouette ────────────────────────────────────
    st.markdown("## 📐 Optimal K — Elbow & Silhouette")
    k_range, inertias, sils = _elbow(proc_df, feature_cols)

    c1, c2 = st.columns(2)
    with c1:
        fig_e = go.Figure(go.Scatter(
            x=k_range, y=inertias, mode="lines+markers",
            line=dict(color="#7c4dff",width=2), marker=dict(size=8),
        ))
        fig_e.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            title="Elbow Curve (Inertia vs K)",
            xaxis_title="K", yaxis_title="Inertia",
            margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_e, use_container_width=True)

    with c2:
        fig_s = go.Figure(go.Scatter(
            x=k_range, y=sils, mode="lines+markers",
            line=dict(color="#00c853",width=2), marker=dict(size=8),
        ))
        fig_s.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            title="Silhouette Score vs K (higher = better)",
            xaxis_title="K", yaxis_title="Silhouette Score",
            margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_s, use_container_width=True)

    best_k = k_range[int(np.argmax(sils))]
    k = st.slider(
        "Select K:", min_value=2, max_value=8,
        value=min(best_k, 5),
        help=f"Silhouette score peak at K={best_k}",
    )
    st.caption(f"📌 Silhouette score suggests **K={best_k}** as optimal.")

    # ── Run clustering ────────────────────────────────────────
    labels, X2d, km, scaler_c, imp_c, avail_feats = _cluster(proc_df, feature_cols, k)

    aug = raw_df.copy()
    aug["Cluster"] = labels

    # Save to session for predictor tab
    st.session_state["cluster_model"]  = km
    st.session_state["cluster_scaler"] = scaler_c
    st.session_state["cluster_imp"]    = imp_c
    st.session_state["cluster_feats"]  = avail_feats
    st.session_state["cluster_k"]      = k

    # ── PCA Scatter ───────────────────────────────────────────
    st.markdown("---")
    st.markdown(f"## 🗺️ Cluster Visualisation (PCA 2D) — K={k}")

    pca_df = pd.DataFrame({
        "PC1":     X2d[:,0], "PC2": X2d[:,1],
        "Cluster": labels.astype(str),
        "OrgType": raw_df["Q2_OrgType"].values,
        "Region":  raw_df["Q4_Region"].values,
        "Budget":  pd.to_numeric(raw_df["Q23_BudgetINR_Numeric"],
                                  errors="coerce").values,
    })
    fig_pca = px.scatter(
        pca_df, x="PC1", y="PC2", color="Cluster",
        hover_data=["OrgType","Region","Budget"],
        color_discrete_sequence=px.colors.qualitative.Bold,
        title=f"Customer Clusters in PCA Space (K={k})",
        opacity=0.65,
    )
    fig_pca.update_traces(marker=dict(size=5))
    fig_pca.update_layout(
        template="plotly_dark", height=500,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        margin=dict(t=40,b=20),
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    # ── Persona Cards ─────────────────────────────────────────
    st.markdown("---")
    st.markdown("## 🃏 Cluster Persona Cards")

    cluster_ids = sorted(aug["Cluster"].unique())
    cols_per_row = 3
    for i in range(0, len(cluster_ids), cols_per_row):
        row_ids  = cluster_ids[i:i+cols_per_row]
        row_cols = st.columns(cols_per_row)
        for cid, col_obj in zip(row_ids, row_cols):
            sub = aug[aug["Cluster"]==cid]
            n   = len(sub)
            med_b = pd.to_numeric(sub["Q23_BudgetINR_Numeric"],
                                   errors="coerce").median()
            top_org    = sub["Q2_OrgType"].value_counts().idxmax()
            top_region = sub["Q4_Region"].value_counts().idxmax()
            likely_pct = sub["Q24_AdoptionLikelihood"].isin(
                ["Likely","Very Likely"]).mean() * 100
            crisis_pct = sub["Q_CrisisHistory"].isin(
                ["Yes - major business impact","Yes - minor impact"]).mean() * 100

            pname, pdesc, paction = PERSONAS.get(
                cid, (f"Cluster {cid}", "Mixed profile", "Analyse further")
            )
            col_obj.markdown(
                f"""
                <div style="background:linear-gradient(135deg,#1e2140,#252a45);
                border:1px solid #3a3f6b;border-radius:14px;padding:16px;
                margin-bottom:12px;min-height:210px;">
                <h4 style="color:#e8eaf6;margin:0 0 4px 0">{pname}</h4>
                <p style="color:#9e9ec0;font-size:12px;margin:0 0 8px 0">{pdesc}</p>
                <hr style="border-color:#3a3f6b;margin:6px 0"/>
                <b style="color:#ffd740">N = {n:,}</b> &nbsp;·&nbsp;
                <b style="color:#69f0ae">₹{med_b:,.0f}/mo</b><br/>
                <small style="color:#9e9ec0">
                Top org: {top_org}<br/>
                Top region: {top_region}<br/>
                Likely to adopt: {likely_pct:.1f}%<br/>
                Had crisis: {crisis_pct:.1f}%
                </small>
                <hr style="border-color:#3a3f6b;margin:6px 0"/>
                <small style="color:#80cbc4">💡 <i>{paction}</i></small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Cluster deep-dive ─────────────────────────────────────
    st.markdown("---")
    st.markdown("## 📊 Cluster Deep-Dive")

    sel = st.selectbox(
        "Select cluster to explore:",
        cluster_ids,
        format_func=lambda x: PERSONAS.get(x,(f"Cluster {x}",))[0],
    )
    sub_c = aug[aug["Cluster"]==sel]

    ca, cb, cc = st.columns(3)
    for col_obj, col_name, title in [
        (ca,"Q2_OrgType","Org Type"),
        (cb,"Q24_AdoptionLikelihood","Adoption Likelihood"),
        (cc,"Q23_BudgetBand","Budget Band"),
    ]:
        vc = sub_c[col_name].value_counts()
        fig_p = px.pie(
            values=vc.values, names=vc.index, title=title, hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel,
        )
        fig_p.update_layout(
            template="plotly_dark", height=260,
            paper_bgcolor="#1e2140", margin=dict(t=30,b=5),
        )
        col_obj.plotly_chart(fig_p, use_container_width=True)

    # ── Download ──────────────────────────────────────────────
    st.markdown("---")
    csv_bytes = aug.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Cluster-Labelled Dataset",
        data=csv_bytes,
        file_name="EmotionOS_Clustered.csv",
        mime="text/csv",
    )

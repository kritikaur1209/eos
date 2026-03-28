# ============================================================
#  tab_predictor.py  —  New Client Predictor
#  CSV upload (bulk) or manual form → strategy card
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import io

from sklearn.ensemble       import RandomForestClassifier, GradientBoostingRegressor
from sklearn.impute         import SimpleImputer
from sklearn.model_selection import train_test_split

from data_loader import preprocess_data, TARGET_CLASS, TARGET_REG

CLASS_NAMES  = ["Very Unlikely","Unlikely","Neutral","Likely","Very Likely"]
CLASS_COLORS = ["#ff1744","#ff6e40","#ffd740","#69f0ae","#00c853"]

PERSONAS = {
    0: ("🔴 Crisis-Burnt Believers",     "Lead with Crisis Alerts + EBS"),
    1: ("🟠 Data-Forward Scalers",       "Full platform + Segmentation Engine"),
    2: ("🟡 Curious but Cautious",       "Case studies + free Starter trial"),
    3: ("🟢 Digitally Aware Late Majority","Freemium entry + ease-of-use focus"),
    4: ("🔵 Agency Amplifiers",          "White-label partnership + volume pricing"),
    5: ("🟣 Silent Loyalists",           "Loyalty programme + upsell features"),
}


# ── Train models on full dataset ─────────────────────────────
@st.cache_resource(show_spinner="Building prediction models…")
def _get_models(_proc_df, _feature_cols):
    # Classification
    X = _proc_df[_feature_cols].copy()
    y = _proc_df[TARGET_CLASS].copy()
    m = y.notna()
    X, y = X[m], y[m].astype(int) - 1
    imp_c = SimpleImputer(strategy="median")
    X = pd.DataFrame(imp_c.fit_transform(X), columns=_feature_cols)
    rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                 random_state=42, n_jobs=-1)
    rf.fit(X, y)

    # Regression
    X2 = _proc_df[_feature_cols].copy()
    yr = pd.to_numeric(_proc_df[TARGET_REG], errors="coerce")
    m2 = yr.notna() & (yr >= 0)
    X2, yr = X2[m2], yr[m2]
    imp_r = SimpleImputer(strategy="median")
    X2 = pd.DataFrame(imp_r.fit_transform(X2), columns=_feature_cols)
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                    learning_rate=0.05, random_state=42)
    gb.fit(X2, np.log1p(yr))

    return rf, gb, imp_c, imp_r


def _predict(row_proc, feature_cols, rf, gb, imp_c, imp_r):
    X = row_proc[feature_cols].copy()
    for c in feature_cols:
        if c not in X.columns:
            X[c] = 0
    X = X[feature_cols]
    Xc = pd.DataFrame(imp_c.transform(X), columns=feature_cols)
    proba = rf.predict_proba(Xc)[0]
    # pad if fewer classes returned
    if len(proba) < 5:
        proba = np.pad(proba, (0, 5-len(proba)))
    pred_idx   = int(np.argmax(proba))
    adopt_lbl  = CLASS_NAMES[pred_idx]

    Xr  = pd.DataFrame(imp_r.transform(X), columns=feature_cols)
    bud = float(np.expm1(gb.predict(Xr)[0]))

    return adopt_lbl, proba, bud


def _strategy_card(org_type, region, adopt_lbl, budget, proba, cluster_id=None):
    urgency = float(np.clip(
        proba[3]*10 + proba[4]*20 + proba[2]*3 + proba[1]*(-3) + proba[0]*(-8),
        0, 10
    ))
    urg_color = "#00c853" if urgency>=7 else "#ffd740" if urgency>=4 else "#ff6e40"

    if budget >= 100000:
        tier, price = "Enterprise", "₹2,00,000+/mo"
    elif budget >= 30000:
        tier, price = "Growth",     "₹50,000/mo"
    else:
        tier, price = "Starter",    "₹15,000/mo"

    features = {
        "Enterprise": "EBS + Omnichannel Dashboard + Crisis Alerts + Segmentation Engine",
        "Growth":     "EBS + Omnichannel Dashboard + Campaign Optimizer",
        "Starter":    "EBS + Basic Sentiment Dashboard",
    }[tier]

    pname, ptip = PERSONAS.get(cluster_id, ("Unknown","Analyse further"))

    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#1a2035,#1e2a45);
        border:1px solid #3a3f6b;border-radius:16px;padding:24px;margin:12px 0;">

        <h3 style="color:#e8eaf6;margin:0 0 4px 0">🚀 Sales Strategy Card</h3>
        <p style="color:#9e9ec0;margin:0 0 16px 0">{org_type} · {region}</p>

        <div style="display:flex;gap:16px;flex-wrap:wrap;margin-bottom:16px;">
            <div style="background:#252a45;border-radius:10px;
            padding:12px 20px;flex:1;min-width:120px;">
                <div style="color:#9e9ec0;font-size:11px">ADOPTION PREDICTION</div>
                <div style="color:#ffd740;font-size:22px;font-weight:700">{adopt_lbl}</div>
            </div>
            <div style="background:#252a45;border-radius:10px;
            padding:12px 20px;flex:1;min-width:120px;">
                <div style="color:#9e9ec0;font-size:11px">PREDICTED BUDGET</div>
                <div style="color:#69f0ae;font-size:22px;font-weight:700">
                ₹{budget:,.0f}/mo</div>
            </div>
            <div style="background:#252a45;border-radius:10px;
            padding:12px 20px;flex:1;min-width:120px;">
                <div style="color:#9e9ec0;font-size:11px">RECOMMENDED TIER</div>
                <div style="color:#80cbc4;font-size:22px;font-weight:700">{tier}</div>
                <div style="color:#9e9ec0;font-size:11px">{price}</div>
            </div>
            <div style="background:#252a45;border-radius:10px;
            padding:12px 20px;flex:1;min-width:120px;">
                <div style="color:#9e9ec0;font-size:11px">URGENCY SCORE</div>
                <div style="color:{urg_color};font-size:22px;font-weight:700">
                {urgency:.1f}/10</div>
            </div>
        </div>

        <hr style="border-color:#3a3f6b;margin:12px 0"/>
        <b style="color:#e8eaf6">🎯 Feature Pitch:</b>
        <p style="color:#cfd8dc;margin:4px 0 12px 0">{features}</p>

        <b style="color:#e8eaf6">🧩 Customer Tribe:</b>
        <p style="color:#cfd8dc;margin:4px 0 4px 0">{pname}</p>
        <p style="color:#80cbc4;margin:0 0 0 0"><i>💡 {ptip}</i></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Probability bar
    fig = go.Figure(go.Bar(
        x=CLASS_NAMES,
        y=[round(p*100,1) for p in proba],
        marker_color=CLASS_COLORS,
        text=[f"{p*100:.1f}%" for p in proba],
        textposition="outside",
    ))
    fig.update_layout(
        template="plotly_dark", height=280,
        plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
        title="Adoption Probability Distribution",
        yaxis_title="Probability (%)",
        margin=dict(t=40,b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Default row values for single-brand form ─────────────────
_DEFAULTS = {
    "Q1_Role":"Marketing Manager","Q18_RegionalLanguageImportance":"Somewhat important",
    "Q20_WhiteLabelInterest":"N/A - not an agency",
    "Q22_PreferredPricingModel":"Monthly subscription",
    "Q23_BudgetBand":"15K-50K","Q_DecisionStyle":"Data/case studies",
    "Q_BudgetAuthority":"CMO/VP","Q_StakeholderCount":"2-3",
    "Q_AdoptionTrigger":"A specific data gap",
    "Q_InternalBarrier":"Price/ROI justification",
    "Q_CurrentSentimentTool":"No - didn't know such tools existed",
    "Q_CurrentToolSatisfaction":0,"Q_SwitchingIntent":"Likely",
    "Q_AnalyticsReviewFrequency":"Monthly","Q_AnalyticsTeamSize":"1",
    "Q_CrisisResponseTime":"Within a week",
    "Q_EmotionalROIMeasured":"No - but would like to",
    "Q_DataPrivacyConcern":"Somewhat concerned",
    "Q_EmotionalDataImportance":3.0,"Q_BrandVsRevenuePriority":3.0,
    "Q14_CrisisFrequency":"Occasionally",
    "Q15_CampaignBackfire":"Not sure - didn't track",
    "Q23_BudgetINR_Numeric":0.0,"Q24_AdoptionLikelihood":"Neutral",
    "Q24_AdoptionLikelihood_Ordinal":3,"Adoption_Score_Raw":10.0,
    "Q7_DataSources":"Social Media|Website/App Analytics",
    "Q8_AnalyticsTools":"Google Analytics/Looker Studio",
    "Q9_CampaignStrategies":"Performance/Paid Advertising|Content Marketing",
    "Q10_SuccessMetrics":"ROI/Revenue Generated|Engagement Rate",
    "Q13_MarketingChallenges":"Understanding WHY customers feel the way they do",
    "Q16_FeatureInterest":"Emotional Brand Score (EBS)|Omnichannel Sentiment Dashboard",
    "Q17_PreferredChannels":"Instagram/Facebook|Google/App Store Reviews",
    "Q19_PreferredOutputFormat":"Real-time dashboard with visual charts",
    "Q_AdoptionBlockers":"Cost|ROI uncertainty",
    "Q_CrisisImpactType":"","Q_RequiredIntegrations":"Meta Ads Manager",
}


def render_predictor(proc_df, feature_cols, raw_df, encoders):
    st.markdown("# 🚀 New Client Predictor")
    st.markdown(
        "Upload a CSV of new potential brands **or** fill the quick form below. "
        "Get **adoption prediction**, **budget forecast**, **cluster assignment**, "
        "and a personalised **Sales Strategy Card** instantly."
    )
    st.markdown("---")

    # Get models (pass immutable hashable objects)
    rf, gb, imp_c, imp_r = _get_models(proc_df, feature_cols)

    # Cluster model (set by clustering tab; optional)
    km        = st.session_state.get("cluster_model")
    km_sc     = st.session_state.get("cluster_scaler")
    km_imp    = st.session_state.get("cluster_imp")
    km_feats  = st.session_state.get("cluster_feats", [])

    tab_up, tab_form = st.tabs(["📂 CSV Upload (Bulk)", "📝 Manual Entry (Single)"])

    # ══════════════════════════════════════════════════════════
    #  CSV UPLOAD
    # ══════════════════════════════════════════════════════════
    with tab_up:
        st.markdown("## 📂 Bulk Prediction via CSV Upload")

        # Template download
        tmpl = pd.DataFrame(columns=list(raw_df.columns[:20]))
        st.download_button(
            "⬇️ Download CSV Template",
            data=tmpl.to_csv(index=False).encode(),
            file_name="EmotionOS_NewClients_Template.csv",
            mime="text/csv",
        )

        up_file = st.file_uploader("Upload new clients CSV", type=["csv"],
                                    key="bulk_upload")
        if up_file is not None:
            new_df = pd.read_csv(up_file)
            st.success(f"✅ Loaded **{len(new_df):,}** records.")
            st.dataframe(new_df.head(5), use_container_width=True)

            with st.spinner("Predicting…"):
                np_proc, _, _ = preprocess_data(new_df)
                for c in feature_cols:
                    if c not in np_proc.columns:
                        np_proc[c] = 0
                np_proc = np_proc[feature_cols]

                Xc = pd.DataFrame(imp_c.transform(np_proc), columns=feature_cols)
                Xr = pd.DataFrame(imp_r.transform(np_proc), columns=feature_cols)

                prob_all   = rf.predict_proba(Xc)
                # ensure 5 columns
                if prob_all.shape[1] < 5:
                    pad = np.zeros((prob_all.shape[0], 5-prob_all.shape[1]))
                    prob_all = np.hstack([prob_all, pad])

                adopt_lbls = [CLASS_NAMES[i] for i in np.argmax(prob_all, axis=1)]
                likely_p   = prob_all[:,3] + prob_all[:,4]
                budgets    = np.expm1(gb.predict(Xr))

                out = new_df.copy()
                out["Predicted_Adoption"]     = adopt_lbls
                out["P_Likely_VeryLikely"]    = likely_p.round(3)
                out["Predicted_Budget_INR"]   = budgets.round(0).astype(int)

                if km is not None and km_feats:
                    avk = [c for c in km_feats if c in np_proc.columns]
                    Xk  = pd.DataFrame(
                        km_sc.transform(km_imp.transform(np_proc[avk])),
                        columns=avk,
                    )
                    clusters = km.predict(Xk)
                    out["Predicted_Cluster"] = clusters
                    out["Cluster_Persona"]   = [
                        PERSONAS.get(int(c),(f"Cluster {c}",""))[0]
                        for c in clusters
                    ]

            st.markdown("### 📊 Prediction Results")
            show = [c for c in [
                "Respondent_ID","Q2_OrgType","Q4_Region",
                "Predicted_Adoption","P_Likely_VeryLikely",
                "Predicted_Budget_INR","Predicted_Cluster","Cluster_Persona",
            ] if c in out.columns]
            st.dataframe(out[show], use_container_width=True, hide_index=True)

            # Summary chart
            vc = pd.Series(adopt_lbls).value_counts().reset_index()
            vc.columns = ["Adoption","Count"]
            fig_s = px.bar(
                vc, x="Adoption", y="Count",
                color="Adoption",
                color_discrete_map=dict(zip(CLASS_NAMES,CLASS_COLORS)),
                title="Predicted Adoption Distribution",
                text="Count",
            )
            fig_s.update_traces(textposition="outside")
            fig_s.update_layout(
                template="plotly_dark", height=320,
                plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
                showlegend=False, margin=dict(t=40,b=20),
            )
            st.plotly_chart(fig_s, use_container_width=True)

            st.download_button(
                "⬇️ Download Predictions CSV",
                data=out.to_csv(index=False).encode(),
                file_name="EmotionOS_Predictions.csv",
                mime="text/csv",
            )

    # ══════════════════════════════════════════════════════════
    #  MANUAL FORM
    # ══════════════════════════════════════════════════════════
    with tab_form:
        st.markdown("## 📝 Single Brand — Manual Entry")
        st.markdown("Fill in what you know. Unknown fields are auto-imputed.")

        with st.form("brand_form", clear_on_submit=False):
            st.markdown("**🏢 Organisation**")
            f1,f2,f3 = st.columns(3)
            org_type = f1.selectbox("Org Type",[
                "D2C Brand","FMCG/CPG","E-commerce Platform",
                "Marketing/Creative Agency","SaaS/Tech Startup",
                "Enterprise/MNC","SME","Non-Profit/Government",
            ])
            org_size = f2.selectbox("Org Size",[
                "Solo/Freelancer","2-10","11-50","51-200","201-1000","1000+",
            ],index=2)
            region = f3.selectbox("Region",[
                "India-Metro","India-Tier2/3","Southeast Asia",
                "Middle East","Europe","North America","Other",
            ])

            f4,f5 = st.columns(2)
            revenue = f4.selectbox("Annual Revenue",[
                "Under 50L/<60K","50L-2Cr/60K-240K","2Cr-10Cr/240K-1.2M",
                "10Cr-100Cr/1.2M-12M","Above 100Cr/12M+",
            ],index=1)
            mkt_bud = f5.selectbox("Marketing Budget",[
                "Under 5L/<6K","5L-25L/6K-30K","25L-1Cr/30K-120K",
                "1Cr-5Cr/120K-600K","Above 5Cr/600K+",
            ],index=1)

            st.markdown("**🧠 Psychographics**")
            g1,g2,g3 = st.columns(3)
            tech_p = g1.selectbox("Tech Adoption Style",[
                "Innovator - adopt cutting-edge early",
                "Early Adopter - adopt after seeing competitor success",
                "Early Majority - adopt proven solutions",
                "Late Majority - wait for industry standard",
                "Laggard - move only when forced",
            ],index=1)
            ai_t = g2.selectbox("AI Trust Level",[
                "Trust AI insights and act on them",
                "Use AI as one input among many",
                "Skeptical but open",
                "Don't trust AI recommendations",
            ],index=1)
            ei_aw = g3.selectbox("EI Awareness",[
                "Very aware - already use tools","Somewhat aware",
                "Slightly aware","Not aware at all",
            ],index=1)

            st.markdown("**📊 Analytics & Crisis**")
            h1,h2,h3 = st.columns(3)
            crisis_h = h1.selectbox("Crisis History",[
                "Yes - major business impact","Yes - minor impact",
                "No - but came close","No - never",
            ])
            literacy = h2.selectbox("Team Data Literacy",[
                "Very high - data-first culture","High - most are comfortable",
                "Moderate - mixed team","Low - struggle with complex tools",
                "Very low - need heavy hand-holding",
            ],index=2)
            data_drv = h3.slider("Data-Driven Decision %",0,100,50,5)

            i1,i2 = st.columns(2)
            ei_rat = i1.slider("Self-Rated EI (1–5)",1,5,2)
            ann_cp = i2.number_input("Annual Campaigns",1,200,15)

            st.markdown("**💰 Budget**")
            cur_spend = st.selectbox("Current SaaS Spend",[
                "Zero - no tools","1K-10K/month","10K-50K/month",
                "50K-2L/month","Above 2L/month",
            ])

            submitted = st.form_submit_button("🔮 Predict & Generate Strategy Card")

        if submitted:
            row = {
                **_DEFAULTS,
                "Q2_OrgType":               org_type,
                "Q3_OrgSize":               org_size,
                "Q4_Region":                region,
                "Q5_AnnualRevenue":         revenue,
                "Q6_MarketingBudget":       mkt_bud,
                "Q_TechAdoptionProfile":    tech_p,
                "Q_AITrustLevel":           ai_t,
                "Q11_EIAwareness":          ei_aw,
                "Q_CrisisHistory":          crisis_h,
                "Q_TeamDataLiteracy":       literacy,
                "Q_DataDrivenDecisionPct":  float(data_drv),
                "Q12_EmotionalInsightRating": float(ei_rat),
                "Q_AnnualCampaigns":        float(ann_cp),
                "Q21_CurrentSaaSSpend":     cur_spend,
            }
            new_single = pd.DataFrame([row])

            with st.spinner("Running models…"):
                sp, _, _ = preprocess_data(new_single)
                for c in feature_cols:
                    if c not in sp.columns:
                        sp[c] = 0
                sp = sp[feature_cols]

                adopt_lbl, proba, budget = _predict(
                    sp, feature_cols, rf, gb, imp_c, imp_r
                )

                cluster_id = None
                if km is not None and km_feats:
                    avk = [c for c in km_feats if c in sp.columns]
                    Xk  = km_sc.transform(km_imp.transform(sp[avk]))
                    cluster_id = int(km.predict(Xk)[0])

            st.markdown("---")
            _strategy_card(org_type, region, adopt_lbl, budget,
                           proba, cluster_id)

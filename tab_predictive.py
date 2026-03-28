# ============================================================
#  tab_predictive.py  —  Predictive Models
#  Classification : Random Forest + Logistic Regression
#  Regression     : Gradient Boosting + Linear Regression
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection  import train_test_split
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model     import LogisticRegression, LinearRegression
from sklearn.preprocessing    import label_binarize, StandardScaler
from sklearn.metrics          import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_curve, auc,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.impute           import SimpleImputer

TARGET_CLASS = "Q24_AdoptionLikelihood"
TARGET_REG   = "Q23_BudgetINR_Numeric"
CLASS_NAMES  = ["Very Unlikely","Unlikely","Neutral","Likely","Very Likely"]
CLASS_COLORS = ["#ff1744","#ff6e40","#ffd740","#69f0ae","#00c853"]


# ── Helpers ───────────────────────────────────────────────────
def _prep_class(proc_df, feature_cols):
    X = proc_df[feature_cols].copy()
    y = proc_df[TARGET_CLASS].copy()
    mask = y.notna()
    X, y = X[mask], y[mask].astype(int) - 1   # 1-5 → 0-4
    imp = SimpleImputer(strategy="median")
    X = pd.DataFrame(imp.fit_transform(X), columns=feature_cols)
    return X, y, imp


def _prep_reg(proc_df, feature_cols):
    X  = proc_df[feature_cols].copy()
    yr = pd.to_numeric(proc_df[TARGET_REG], errors="coerce")
    mask = yr.notna() & (yr >= 0)
    X, yr = X[mask], yr[mask]
    ylog = np.log1p(yr)
    imp = SimpleImputer(strategy="median")
    X = pd.DataFrame(imp.fit_transform(X), columns=feature_cols)
    return X, yr.values, ylog.values, imp


# ── Cached model trainers ─────────────────────────────────────
@st.cache_resource(show_spinner="Training classification models…")
def _train_cls(_proc_df, _feature_cols):
    X, y, imp = _prep_class(_proc_df, _feature_cols)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                 random_state=42, n_jobs=-1)
    rf.fit(Xtr, ytr)

    sc = StandardScaler()
    lr = LogisticRegression(max_iter=1000, random_state=42, C=0.5)
    lr.fit(sc.fit_transform(Xtr), ytr)

    return rf, lr, sc, imp, Xtr, Xte, ytr, yte


@st.cache_resource(show_spinner="Training regression models…")
def _train_reg(_proc_df, _feature_cols):
    X, yr_raw, yr_log, imp = _prep_reg(_proc_df, _feature_cols)
    Xtr, Xte, yltr, ylte = train_test_split(
        X, yr_log, test_size=0.2, random_state=42
    )
    _, _, yrtr, yrte = train_test_split(
        X, yr_raw, test_size=0.2, random_state=42
    )

    gb = GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                    learning_rate=0.05, random_state=42)
    gb.fit(Xtr, yltr)

    sc = StandardScaler()
    lr = LinearRegression()
    lr.fit(sc.fit_transform(Xtr), yltr)

    return gb, lr, sc, imp, Xtr, Xte, yltr, ylte, yrtr, yrte


# ── Main render ───────────────────────────────────────────────
def render_predictive(proc_df: pd.DataFrame,
                      feature_cols: list,
                      raw_df: pd.DataFrame):

    st.markdown("# 🤖 Predictive Models")
    st.markdown(
        "**Classification** — Will a brand adopt EmotionOS?  \n"
        "**Regression** — How much will they spend per month?"
    )

    tab_cls, tab_reg = st.tabs(["🎯 Classification", "💰 Regression"])

    # ══════════════════════════════════════════════════════════
    #  CLASSIFICATION
    # ══════════════════════════════════════════════════════════
    with tab_cls:
        st.markdown("## 🎯 Classification — Adoption Likelihood")
        st.markdown(
            "**Target:** `Q24_AdoptionLikelihood` — 5 classes  \n"
            "**Models:** Random Forest (primary) · Logistic Regression (baseline)"
        )

        rf, lr, sc_cls, imp_cls, Xtr, Xte, ytr, yte = _train_cls(
            proc_df, feature_cols
        )

        Xte_sc  = sc_cls.transform(Xte)
        rf_pred = rf.predict(Xte)
        lr_pred = lr.predict(Xte_sc)
        rf_prob = rf.predict_proba(Xte)
        lr_prob = lr.predict_proba(Xte_sc)

        # ── Summary metrics ─────────────────────────────────
        st.markdown("### 📊 Model Performance Metrics")

        def _mrow(name, yt, yp):
            return {
                "Model":          name,
                "Accuracy":       f"{accuracy_score(yt,yp):.4f}",
                "Precision (W)":  f"{precision_score(yt,yp,average='weighted',zero_division=0):.4f}",
                "Recall (W)":     f"{recall_score(yt,yp,average='weighted',zero_division=0):.4f}",
                "F1 (weighted)":  f"{f1_score(yt,yp,average='weighted',zero_division=0):.4f}",
                "F1 (macro)":     f"{f1_score(yt,yp,average='macro',zero_division=0):.4f}",
            }

        st.dataframe(
            pd.DataFrame([_mrow("Random Forest",rf_pred.__class__.__name__,0)
                          if False else _mrow("Random Forest",yte,rf_pred),
                          _mrow("Logistic Regression",yte,lr_pred)]),
            use_container_width=True, hide_index=True,
        )

        # ── Confusion matrices ───────────────────────────────
        st.markdown("### 🔲 Confusion Matrices")
        cm1 = confusion_matrix(yte, rf_pred, labels=list(range(5)))
        cm2 = confusion_matrix(yte, lr_pred, labels=list(range(5)))

        def _cm_fig(cm, title):
            fig, ax = plt.subplots(figsize=(5,4))
            fig.patch.set_facecolor("#1e2140")
            ax.set_facecolor("#1e2140")
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                ax=ax, linewidths=0.5, cbar=False,
            )
            ax.set_title(title, color="white", pad=8, fontsize=11)
            ax.set_xlabel("Predicted", color="white")
            ax.set_ylabel("Actual",    color="white")
            ax.tick_params(colors="white", labelrotation=25, labelsize=8)
            plt.tight_layout()
            return fig

        col1, col2 = st.columns(2)
        col1.pyplot(_cm_fig(cm1, "Random Forest"))
        col2.pyplot(_cm_fig(cm2, "Logistic Regression"))
        plt.close("all")

        # ── Per-class report ─────────────────────────────────
        st.markdown("### 📋 Per-Class Classification Report (Random Forest)")
        report = classification_report(
            yte, rf_pred, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0,
        )
        report_df = pd.DataFrame(report).T.iloc[:5].round(3)
        report_df.index = CLASS_NAMES
        st.dataframe(report_df[["precision","recall","f1-score","support"]],
                     use_container_width=True)

        # ── ROC Curves ───────────────────────────────────────
        st.markdown("### 📈 ROC Curves — Random Forest (One-vs-Rest)")
        n_cls  = 5
        yte_b  = label_binarize(yte, classes=list(range(n_cls)))

        fig_roc = go.Figure()
        for i, (cname, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
            if i < rf_prob.shape[1] and yte_b.shape[1] > i:
                fpr, tpr, _ = roc_curve(yte_b[:, i], rf_prob[:, i])
                roc_auc = auc(fpr, tpr)
                fig_roc.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode="lines",
                    name=f"{cname} (AUC={roc_auc:.3f})",
                    line=dict(color=color, width=2),
                ))
        fig_roc.add_shape(type="line", x0=0,y0=0,x1=1,y1=1,
                          line=dict(dash="dash",color="gray"))
        fig_roc.update_layout(
            template="plotly_dark", height=440,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            title="ROC Curves — One-vs-Rest",
            legend=dict(x=0.55,y=0.12,bgcolor="rgba(0,0,0,0.4)"),
            margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

        # ── Feature importance ───────────────────────────────
        st.markdown("### 🏆 Top 20 Feature Importances — Random Forest")
        fi = pd.Series(rf.feature_importances_, index=feature_cols)
        top20 = fi.sort_values(ascending=False).head(20)
        clean = {c: c.replace("_enc","").replace("Q_","").replace("__"," | ")
                 for c in top20.index}
        fig_fi = px.bar(
            x=top20.values,
            y=[clean.get(i,i) for i in top20.index],
            orientation="h",
            color=top20.values, color_continuous_scale="Viridis",
            title="Feature Importance (Mean Decrease in Impurity)",
            labels={"x":"Importance","y":"Feature"},
            text=top20.values.round(4),
        )
        fig_fi.update_traces(textposition="outside")
        fig_fi.update_layout(
            template="plotly_dark", height=540,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False,
            yaxis=dict(categoryorder="total ascending"),
            margin=dict(t=40,b=10,r=100),
        )
        st.plotly_chart(fig_fi, use_container_width=True)

        # ── Warm leads table ─────────────────────────────────
        st.markdown("### 🔥 Top 50 Warm Leads (Highest Predicted Adoption Probability)")
        X_all = pd.DataFrame(
            imp_cls.transform(proc_df[feature_cols]), columns=feature_cols
        )
        prob_all   = rf.predict_proba(X_all)
        adopt_prob = prob_all[:, 3] + prob_all[:, 4]   # Likely + Very Likely

        leads = raw_df.copy()
        leads["Adoption_Probability"] = adopt_prob
        leads = leads.sort_values("Adoption_Probability", ascending=False).head(50)
        show_cols = [c for c in [
            "Respondent_ID","Q2_OrgType","Q4_Region","Q3_OrgSize",
            "Q23_BudgetBand","Q_InternalBarrier",
            "Q24_AdoptionLikelihood","Adoption_Probability",
        ] if c in leads.columns]
        disp = leads[show_cols].copy()
        disp["Adoption_Probability"] = disp["Adoption_Probability"].round(3)
        st.dataframe(disp, use_container_width=True, hide_index=True)

    # ══════════════════════════════════════════════════════════
    #  REGRESSION
    # ══════════════════════════════════════════════════════════
    with tab_reg:
        st.markdown("## 💰 Regression — Monthly Budget Prediction")
        st.markdown(
            "**Target:** `Q23_BudgetINR_Numeric` (INR/month, log-transformed)  \n"
            "**Models:** Gradient Boosting (primary) · Linear Regression (baseline)"
        )

        gb, lr_r, sc_reg, imp_reg, Xtr_r, Xte_r, yltr, ylte, yrtr, yrte = \
            _train_reg(proc_df, feature_cols)

        gb_log = gb.predict(Xte_r)
        lr_log = lr_r.predict(sc_reg.transform(Xte_r))
        gb_raw = np.expm1(gb_log)
        lr_raw = np.expm1(lr_log)

        # ── Metrics ──────────────────────────────────────────
        st.markdown("### 📊 Regression Performance Metrics")

        def _rmrow(name, yt, yp):
            rmse = np.sqrt(mean_squared_error(yt, yp))
            mae  = mean_absolute_error(yt, yp)
            r2   = r2_score(yt, yp)
            return {
                "Model":      name,
                "RMSE (INR)": f"₹{rmse:,.0f}",
                "MAE (INR)":  f"₹{mae:,.0f}",
                "R²":         f"{r2:.4f}",
                "Notes":      "Log-transform → back-transform applied",
            }

        st.dataframe(
            pd.DataFrame([
                _rmrow("Gradient Boosting", yrte, gb_raw),
                _rmrow("Linear Regression", yrte, lr_raw),
            ]),
            use_container_width=True, hide_index=True,
        )

        # ── Predicted vs Actual ──────────────────────────────
        st.markdown("### 🎯 Predicted vs Actual Budget (Gradient Boosting)")
        cap = 400000
        pva = pd.DataFrame({
            "Actual (INR)":    np.clip(yrte, 0, cap),
            "Predicted (INR)": np.clip(gb_raw, 0, cap),
        })
        fig_pva = px.scatter(
            pva, x="Actual (INR)", y="Predicted (INR)",
            opacity=0.55, color_discrete_sequence=["#7c4dff"],
            title="Predicted vs Actual Monthly Budget (capped ₹4L for clarity)",
        )
        mx = float(pva.max().max())
        fig_pva.add_shape(type="line", x0=0,y0=0,x1=mx,y1=mx,
                          line=dict(color="#ffd740",dash="dash"))
        fig_pva.update_layout(
            template="plotly_dark", height=420,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_pva, use_container_width=True)

        # ── Residuals ────────────────────────────────────────
        st.markdown("### 📉 Residual Plot (Gradient Boosting)")
        res = yrte - gb_raw
        fig_res = px.scatter(
            x=gb_raw, y=res,
            labels={"x":"Predicted (INR)","y":"Residual (INR)"},
            opacity=0.45, color_discrete_sequence=["#ff6e40"],
            title="Residuals vs Predicted Values",
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="white")
        fig_res.update_layout(
            template="plotly_dark", height=360,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_res, use_container_width=True)

        # ── Distribution of residuals ─────────────────────────
        st.markdown("### 📊 Residual Distribution")
        fig_rh = px.histogram(
            res, nbins=50,
            color_discrete_sequence=["#00b0ff"],
            title="Residual Distribution (should be approximately normal)",
            labels={"value":"Residual (INR)"},
        )
        fig_rh.add_vline(x=0, line_dash="dash", line_color="#ffd740")
        fig_rh.update_layout(
            template="plotly_dark", height=300,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            showlegend=False, margin=dict(t=40,b=20),
        )
        st.plotly_chart(fig_rh, use_container_width=True)

        # ── Feature importance ───────────────────────────────
        st.markdown("### 🏆 Top 20 Feature Importances — Gradient Boosting")
        gb_fi = pd.Series(gb.feature_importances_, index=feature_cols)
        top20r = gb_fi.sort_values(ascending=False).head(20)
        clean_r = {c: c.replace("_enc","").replace("Q_","").replace("__"," | ")
                   for c in top20r.index}
        fig_fir = px.bar(
            x=top20r.values,
            y=[clean_r.get(i,i) for i in top20r.index],
            orientation="h",
            color=top20r.values, color_continuous_scale="Sunset",
            title="Feature Importance — Budget Regression",
            text=top20r.values.round(4),
        )
        fig_fir.update_traces(textposition="outside")
        fig_fir.update_layout(
            template="plotly_dark", height=540,
            plot_bgcolor="#1e2140", paper_bgcolor="#1e2140",
            coloraxis_showscale=False,
            yaxis=dict(categoryorder="total ascending"),
            margin=dict(t=40,b=10,r=100),
        )
        st.plotly_chart(fig_fir, use_container_width=True)

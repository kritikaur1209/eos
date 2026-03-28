# ============================================================
#  data_loader.py  —  Load raw CSV + produce ML-ready dataframe
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os

# ── Ordinal mappings ─────────────────────────────────────────
ORDINAL_MAPS = {
    "Q3_OrgSize": ["Solo/Freelancer","2-10","11-50","51-200","201-1000","1000+"],
    "Q5_AnnualRevenue": [
        "Under 50L/<60K","50L-2Cr/60K-240K","2Cr-10Cr/240K-1.2M",
        "10Cr-100Cr/1.2M-12M","Above 100Cr/12M+",
    ],
    "Q6_MarketingBudget": [
        "Under 5L/<6K","5L-25L/6K-30K","25L-1Cr/30K-120K",
        "1Cr-5Cr/120K-600K","Above 5Cr/600K+",
    ],
    "Q11_EIAwareness": [
        "Not aware at all","Slightly aware",
        "Somewhat aware","Very aware - already use tools",
    ],
    "Q14_CrisisFrequency": [
        "Never - we have proactive monitoring","Rarely",
        "Occasionally","Very frequently",
    ],
    "Q15_CampaignBackfire": [
        "No - campaigns always landed well","Not sure - didn't track",
        "Yes - but minor impact","Yes - significantly damaged brand",
    ],
    "Q18_RegionalLanguageImportance": [
        "Not important","Somewhat important",
        "Very important","Extremely important",
    ],
    "Q21_CurrentSaaSSpend": [
        "Zero - no tools","1K-10K/month","10K-50K/month",
        "50K-2L/month","Above 2L/month",
    ],
    "Q23_BudgetBand": [
        "Would not pay","Under 5K","5K-15K",
        "15K-50K","50K-2L","Above 2L",
    ],
    "Q_TechAdoptionProfile": [
        "Laggard - move only when forced",
        "Late Majority - wait for industry standard",
        "Early Majority - adopt proven solutions",
        "Early Adopter - adopt after seeing competitor success",
        "Innovator - adopt cutting-edge early",
    ],
    "Q_AITrustLevel": [
        "Don't trust AI recommendations","Skeptical but open",
        "Use AI as one input among many","Trust AI insights and act on them",
    ],
    "Q_StakeholderCount": ["1 (just me)","2-3","4-6","7+ with formal procurement"],
    "Q_SwitchingIntent": [
        "Have long-term contracts","Unlikely",
        "N/A - no current tool","Likely","Very likely to switch",
    ],
    "Q_AnalyticsReviewFrequency": [
        "Rarely/Never","Quarterly","Monthly","Weekly","Daily",
    ],
    "Q_AnalyticsTeamSize": ["0 (no one dedicated)","1","2-5","6-15","15+"],
    "Q_CrisisResponseTime": [
        "No process for this","Within a month",
        "Within a week","Within 24 hours","Within hours",
    ],
    "Q_CrisisHistory": [
        "No - never","No - but came close",
        "Yes - minor impact","Yes - major business impact",
    ],
    "Q_DataPrivacyConcern": [
        "Not concerned at all","Mildly concerned",
        "Somewhat concerned","Very concerned - hard blocker",
    ],
    "Q_TeamDataLiteracy": [
        "Very low - need heavy hand-holding",
        "Low - struggle with complex tools",
        "Moderate - mixed team",
        "High - most are comfortable",
        "Very high - data-first culture",
    ],
}

MULTI_SELECT_COLS = [
    "Q7_DataSources","Q8_AnalyticsTools","Q9_CampaignStrategies",
    "Q10_SuccessMetrics","Q13_MarketingChallenges","Q16_FeatureInterest",
    "Q17_PreferredChannels","Q19_PreferredOutputFormat",
    "Q_AdoptionBlockers","Q_CrisisImpactType","Q_RequiredIntegrations",
]

NOMINAL_COLS = [
    "Q1_Role","Q2_OrgType","Q4_Region","Q20_WhiteLabelInterest",
    "Q22_PreferredPricingModel","Q_DecisionStyle","Q_BudgetAuthority",
    "Q_AdoptionTrigger","Q_InternalBarrier","Q_CurrentSentimentTool",
    "Q_EmotionalROIMeasured",
]

NUMERIC_COLS = [
    "Q12_EmotionalInsightRating","Q_EmotionalDataImportance",
    "Q_BrandVsRevenuePriority","Q_DataDrivenDecisionPct",
    "Q_AnnualCampaigns","Q23_BudgetINR_Numeric",
    "Q24_AdoptionLikelihood_Ordinal","Adoption_Score_Raw",
    "Q_CurrentToolSatisfaction",
]

TARGET_CLASS = "Q24_AdoptionLikelihood"
TARGET_REG   = "Q23_BudgetINR_Numeric"


def load_data(file_obj=None) -> pd.DataFrame:
    if file_obj is not None:
        df = pd.read_csv(file_obj)
    else:
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "EmotionOS_Survey_Dataset.csv")
        df = pd.read_csv(path)
    return df


def _encode_ordinal(df: pd.DataFrame, col: str, order: list) -> pd.Series:
    mapping = {v: i for i, v in enumerate(order)}
    return df[col].map(mapping).fillna(-1).astype(int)


def _expand_multi_select(df: pd.DataFrame, col: str) -> pd.DataFrame:
    dummies = df[col].fillna("").str.get_dummies(sep="|")
    clean_cols = []
    for c in dummies.columns:
        c2 = c.strip()
        if not c2:
            continue
        c2 = (c2.replace(" ","_").replace("/","_")
                .replace("(","").replace(")","")
                .replace("-","_").replace("&","and")
                .replace(",","").replace(".",""))
        clean_cols.append(f"{col}__{c2}")
    dummies.columns = clean_cols[:len(dummies.columns)]
    # drop any leftover empty-name column
    dummies = dummies.loc[:, [c for c in dummies.columns if not c.endswith("__")]]
    return dummies


def preprocess_data(df: pd.DataFrame):
    """
    Returns:
        proc_df      — fully encoded dataframe ready for ML
        encoders     — dict of LabelEncoders keyed by column name
        feature_cols — list of feature column names (excl. targets & IDs)
    """
    proc = pd.DataFrame(index=df.index)
    encoders = {}

    # ── Ordinal ──────────────────────────────────────────────
    for col, order in ORDINAL_MAPS.items():
        if col in df.columns:
            proc[col + "_enc"] = _encode_ordinal(df, col, order)

    # ── Numeric ──────────────────────────────────────────────
    for col in NUMERIC_COLS:
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
            med = s.median()
            proc[col] = s.fillna(med if pd.notna(med) else 0)

    # ── Nominal (LabelEncoder) ───────────────────────────────
    for col in NOMINAL_COLS:
        if col in df.columns:
            le = LabelEncoder()
            filled = df[col].fillna("Unknown").astype(str)
            proc[col + "_enc"] = le.fit_transform(filled)
            encoders[col] = le

    # ── Multi-select (one-hot expand) ────────────────────────
    multi_parts = []
    for col in MULTI_SELECT_COLS:
        if col in df.columns:
            exp = _expand_multi_select(df, col)
            if not exp.empty:
                multi_parts.append(exp)
    if multi_parts:
        proc = pd.concat([proc] + multi_parts, axis=1)

    # ── Classification target ────────────────────────────────
    target_map = {
        "Very Unlikely": 1, "Unlikely": 2, "Neutral": 3,
        "Likely": 4,        "Very Likely": 5,
    }
    if TARGET_CLASS in df.columns:
        proc[TARGET_CLASS] = df[TARGET_CLASS].map(target_map).fillna(3).astype(int)
        proc[TARGET_CLASS + "_label"] = df[TARGET_CLASS].fillna("Neutral")
    else:
        proc[TARGET_CLASS] = 3
        proc[TARGET_CLASS + "_label"] = "Neutral"

    # ── Regression target ────────────────────────────────────
    if TARGET_REG in df.columns:
        proc[TARGET_REG] = pd.to_numeric(df[TARGET_REG], errors="coerce").fillna(0)
    else:
        proc[TARGET_REG] = 0.0

    # ── ID passthrough ───────────────────────────────────────
    if "Respondent_ID" in df.columns:
        proc["Respondent_ID"] = df["Respondent_ID"].values

    # ── Remove duplicates ────────────────────────────────────
    proc = proc.loc[:, ~proc.columns.duplicated()]

    # ── Feature list ─────────────────────────────────────────
    exclude = {
        TARGET_CLASS, TARGET_CLASS + "_label",
        TARGET_REG, "Adoption_Score_Raw",
        "Q24_AdoptionLikelihood_Ordinal",
        "Q23_BudgetBand", "Respondent_ID",
    }
    feature_cols = [c for c in proc.columns if c not in exclude]

    return proc, encoders, feature_cols

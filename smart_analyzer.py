# 🧠 Intelligent Data Analyzer

import streamlit as st

# ✅ MUST BE FIRST
st.set_page_config(page_title="Intelligent Data Analyzer", layout="wide")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, confusion_matrix
)


# =========================
# 🎨 THEME
# =========================
def apply_theme(theme):
    colors = {
        "Light": "#ffffff",
        "Dark": "#0f172a",
        "Blue": "#eff6ff",
        "Green": "#f0fdf4"
    }
    st.markdown(f"""
    <style>
    .stApp {{ background-color: {colors[theme]}; }}
    </style>
    """, unsafe_allow_html=True)


# =========================
# 🔍 ANALYZER
# =========================
def detect_time_columns(df):
    cols = []
    for col in df.select_dtypes(include=["object", "category"]).columns:
        sample = df[col].dropna().astype(str).head(100)

        # ✅ FIXED HERE (removed deprecated argument)
        parsed = pd.to_datetime(sample, errors="coerce")

        if len(sample) > 0 and parsed.notna().mean() > 0.7:
            cols.append(col)
    return cols


def analyze_dataset(df):
    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    time_cols = detect_time_columns(df)
    text_cols = [c for c in categorical if df[c].astype(str).str.len().mean() > 20]

    missing = df.isna().sum()

    return {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "numerical_cols": numerical,
        "categorical_cols": categorical,
        "time_cols": time_cols,
        "text_cols": text_cols,
        "clean_columns": int((missing == 0).sum()),
        "unclean_columns": int((missing > 0).sum()),
        "missing_per_column": missing.to_dict()
    }


def auto_feature_selection(df, target):
    drop_cols = []
    reasons = {}

    for col in df.columns:
        if col == target:
            continue

        unique_ratio = df[col].nunique() / len(df)
        if unique_ratio > 0.95:
            drop_cols.append(col)
            reasons[col] = "High uniqueness (ID-like)"
            continue

        if df[col].nunique() <= 1:
            drop_cols.append(col)
            reasons[col] = "Constant column"
            continue

        if df[col].isna().mean() > 0.5:
            drop_cols.append(col)
            reasons[col] = "Too many missing values"
            continue

        if pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(df[target]):
            corr_matrix = df[[col, target]].corr()
            if corr_matrix.shape[0] > 1:
                corr = corr_matrix.iloc[0, 1]
                if pd.notna(corr) and abs(corr) < 0.01:
                    drop_cols.append(col)
                    reasons[col] = "Low correlation with target"
                    continue

    return drop_cols, reasons


# =========================
# 🧠 DECISION ENGINE
# =========================
def decide_analysis(f):
    return [
        {"name": "Statistical", "enabled": len(f["numerical_cols"]) > 0,
         "checklist": {"Has numerical columns": len(f["numerical_cols"]) > 0}},
        {"name": "EDA", "enabled": len(f["numerical_cols"]) > 0 and len(f["categorical_cols"]) > 0,
         "checklist": {"Has numerical columns": len(f["numerical_cols"]) > 0,
                       "Has categorical columns": len(f["categorical_cols"]) > 0}},
        {"name": "Time Series", "enabled": len(f["time_cols"]) > 0,
         "checklist": {"Has time column": len(f["time_cols"]) > 0}},
        {"name": "Text Analysis", "enabled": len(f["text_cols"]) > 0,
         "checklist": {"Has text column": len(f["text_cols"]) > 0}},
        {"name": "Data Cleaning", "enabled": f["unclean_columns"] > 0,
         "checklist": {"Has missing values": f["unclean_columns"] > 0}}
    ]


# =========================
# 🤖 ML ENGINE
# =========================
def decide_ml(df, target):
    y = df[target].dropna()

    if len(y) == 0:
        return None, "No valid target", []

    if pd.api.types.is_numeric_dtype(y):
        if y.nunique() <= 10:
            return ("Classification", "Few unique numeric values",
                    ["Logistic Regression", "Decision Tree", "Random Forest"])
        else:
            return ("Regression", "Continuous numeric target",
                    ["Linear Regression", "Decision Tree", "Random Forest"])

    return ("Classification", "Categorical target",
            ["Logistic Regression", "Decision Tree", "Random Forest"])


# =========================
# 🎛️ SIDEBAR
# =========================
st.sidebar.title("⚙️ Settings")

theme = st.sidebar.selectbox("Theme", ["Light", "Dark", "Blue", "Green"])
apply_theme(theme)

file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

# =========================
# 🚀 MAIN
# =========================
st.title("🧠 Intelligent Data Analyzer")

if file:
    df = pd.read_csv(file)

    target = st.sidebar.selectbox("Select Target Column", df.columns)

    f = analyze_dataset(df)

    st.subheader("📊 Dataset Overview")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Rows", f["n_rows"])
    c2.metric("Columns", f["n_cols"])
    c3.metric("Numerical", len(f["numerical_cols"]))
    c4.metric("Categorical", len(f["categorical_cols"]))
    c5.metric("Clean", f["clean_columns"])
    c6.metric("Missing", f["unclean_columns"])

    st.dataframe(df.head())

    st.subheader("🧠 Decision Engine")
    decisions = decide_analysis(f)
    enabled = []

    for d in decisions:
        if d["enabled"]:
            st.success(f"✅ {d['name']}")
            enabled.append(d["name"])
        else:
            st.error(f"❌ {d['name']}")

        st.write("Checklist:")
        for k, v in d["checklist"].items():
            st.write(f"{'✔' if v else '✖'} {k}")

        reason = ", ".join([k for k, v in d["checklist"].items() if v])
        st.info(f"Reason: {reason if reason else 'Conditions not satisfied'}")

        st.markdown("---")

    st.subheader("🤖 Machine Learning")
    ml_type, reason, models = decide_ml(df, target)

    if ml_type:
        st.success(f"{ml_type}")
        st.info(reason)

        st.write("Suggested Models:")
        for m in models:
            st.write(f"✔ {m}")

        enabled.append("Machine Learning")

    choice = st.selectbox("Select Analysis", enabled)

    if choice == "Statistical":
        st.write(df.describe())

else:
    st.info("Upload dataset to begin 🚀")
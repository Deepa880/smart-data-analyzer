import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

# ===================== PAGE CONFIG =====================
st.set_page_config(page_title="Advanced Data Analyzer", layout="wide")

# ===================== SIDEBAR =====================
st.sidebar.title("🎛️ Controls")

bg_color = st.sidebar.color_picker("Pick Background Color", "#f5f5f5")
plot_palette = st.sidebar.selectbox("Select Color Palette", ["viridis", "coolwarm", "Set2", "Blues"])

st.markdown(f"""
<style>
.stApp {{ background-color: {bg_color}; }}
</style>
""", unsafe_allow_html=True)

page = st.sidebar.radio("📌 Navigate", ["Overview", "EDA", "Advanced Visuals", "ML Models"])

# ✅ FILE TYPE SELECTION FIRST
file_type = st.sidebar.selectbox("Select File Type", ["CSV", "Excel", "JSON", "Text"])

file_types_map = {
    "CSV": ["csv"],
    "Excel": ["xlsx"],
    "JSON": ["json"],
    "Text": ["txt"]
}

file = st.sidebar.file_uploader("Upload File", type=file_types_map[file_type])

# ===================== FILE HANDLER =====================
def load_file(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)

    elif file.name.endswith(".xlsx"):
        return pd.read_excel(file)

    elif file.name.endswith(".json"):
        data = json.load(file)
        return pd.json_normalize(data)

    elif file.name.endswith(".txt"):
        try:
            return pd.read_csv(file, delimiter='\t')
        except:
            return pd.read_csv(file)

    else:
        return None

# ===================== MAIN =====================
st.title("🧠 Advanced Intelligent Data Analyzer")

if file:
    df = load_file(file)

    if df is None:
        st.error("Unsupported file format")
        st.stop()

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    num_cols = df.select_dtypes(include=np.number).columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns

    # ===================== OVERVIEW =====================
    if page == "Overview":
        st.subheader("📊 Dataset Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", df.isna().sum().sum())

        st.write("### Column Types")
        st.write(df.dtypes)

    # ===================== EDA =====================
    elif page == "EDA":
        st.subheader("📊 Exploratory Data Analysis")

        selected_col = st.selectbox("Select Column", df.columns)

        if selected_col in num_cols:
            fig, ax = plt.subplots()
            sns.histplot(df[selected_col], kde=True, ax=ax)
            st.pyplot(fig)

        elif selected_col in cat_cols:
            fig, ax = plt.subplots()
            df[selected_col].value_counts().plot(kind='bar', ax=ax)
            st.pyplot(fig)

        if len(num_cols) > 1:
            st.write("### Correlation Heatmap")
            fig, ax = plt.subplots()
            sns.heatmap(df[num_cols].corr(), annot=True, cmap=plot_palette, ax=ax)
            st.pyplot(fig)

    # ===================== ADVANCED VISUALS =====================
    elif page == "Advanced Visuals":
        st.subheader("📈 Advanced Visualizations")

        if len(num_cols) >= 2:
            x = st.selectbox("X-axis", num_cols)
            y = st.selectbox("Y-axis", num_cols)

            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')

            ax.scatter(df[x], df[y], df[y])

            ax.set_xlabel(x)
            ax.set_ylabel(y)
            ax.set_zlabel("Z")

            st.pyplot(fig)

        if len(num_cols) > 1:
            st.write("### Pairplot")
            fig = sns.pairplot(df[num_cols])
            st.pyplot(fig)

    # ===================== ML =====================
    elif page == "ML Models":
        st.subheader("🤖 Machine Learning")

        target = st.selectbox("Select Target", df.columns)

        data = df.dropna().copy()

        X = pd.get_dummies(data.drop(columns=[target]), drop_first=True)
        y = data[target]

        imputer = SimpleImputer(strategy="mean")
        X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        if y.nunique() > 10:
            model = LinearRegression()
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            st.write("R2 Score:", r2_score(y_test, pred))
            st.write("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))

        else:
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            pred = model.predict(X_test)

            st.write("Accuracy:", accuracy_score(y_test, pred))

else:
    st.info("Upload a file (CSV, Excel, JSON, TXT) to begin 🚀")

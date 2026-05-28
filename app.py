"""
Predictive Trust Monitoring App
Streamlit data product for customer experience trust-risk classification.
"""

import re
from io import BytesIO
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC


st.set_page_config(
    page_title="Predictive Trust Monitoring",
    page_icon="📊",
    layout="wide",
)

REQUIRED_COLUMNS = ["comment_text", "rating_score"]
OPTIONAL_COLUMNS = ["issue_category", "resolution_status"]
TRUST_KEYWORDS = [
    "frustrated", "unresolved", "misled", "confused", "complaint", "angry",
    "no one helped", "waiting", "escalated", "automated", "bot", "repeat",
    "contradicted", "lost confidence", "do not trust", "can't reach support",
]

MODEL_OPTIONS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=250, random_state=42, class_weight="balanced"
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
}


def clean_text(text: str) -> str:
    """Basic NLP cleaning for customer comments."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def keyword_count(text: str) -> int:
    """Count trust-risk keywords in a comment."""
    text = str(text).lower()
    return sum(1 for word in TRUST_KEYWORDS if word in text)


def validate_columns(data: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate required upload columns."""
    missing = [col for col in REQUIRED_COLUMNS if col not in data.columns]
    return len(missing) == 0, missing


def engineer_trust_risk(data: pd.DataFrame) -> pd.DataFrame:
    """
    Create interpretable trust-risk features and label.
    Labeling logic is intentionally transparent for capstone review.
    """
    df = data.copy()
    df["comment_clean"] = df["comment_text"].fillna("").apply(clean_text)
    df["rating_score"] = pd.to_numeric(df["rating_score"], errors="coerce")
    df["trust_keyword_count"] = df["comment_clean"].apply(keyword_count)

    unresolved_flag = 0
    if "resolution_status" in df.columns:
        unresolved_flag = df["resolution_status"].fillna("").str.lower().str.contains(
            "unresolved|open|pending|not resolved|waiting"
        ).astype(int)
    else:
        unresolved_flag = pd.Series(0, index=df.index)

    low_rating = (df["rating_score"] <= 2).astype(int)
    moderate_rating = (df["rating_score"] == 3).astype(int)
    keyword_flag = (df["trust_keyword_count"] > 0).astype(int)

    df["trust_risk_score"] = (
        (2 * low_rating)
        + moderate_rating
        + keyword_flag
        + unresolved_flag
    )

    df["Trust_Risk"] = np.select(
        [df["trust_risk_score"] >= 3, df["trust_risk_score"] == 2],
        ["High", "Medium"],
        default="Low",
    )
    return df


def build_pipeline(model_name: str, categorical_cols: List[str]) -> Pipeline:
    """Build a model pipeline with TF-IDF text features and structured features."""
    numeric_features = ["rating_score", "trust_keyword_count"]
    text_feature = "comment_clean"

    transformers = [
        ("text", TfidfVectorizer(max_features=750, ngram_range=(1, 2)), text_feature),
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric_features),
    ]

    if categorical_cols:
        transformers.append(
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", MODEL_OPTIONS[model_name]),
        ]
    )


def download_report(results_df: pd.DataFrame, metrics: dict) -> bytes:
    """Generate a simple CSV-ready report package."""
    summary = pd.DataFrame([metrics])
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Model Metrics", index=False)
        results_df.to_excel(writer, sheet_name="Predictions", index=False)
    return output.getvalue()


st.title("Predictive Trust Monitoring App")
st.caption("A capstone data product for identifying early trust-risk signals in customer experience feedback")

with st.sidebar:
    st.header("Project Controls")
    data_choice = st.radio("Choose data source", ["Use sample CX data", "Upload my own CSV"])
    model_name = st.selectbox("Select classification algorithm", list(MODEL_OPTIONS.keys()))
    test_size = st.slider("Test set size", min_value=0.20, max_value=0.40, value=0.30, step=0.05)
    st.markdown("---")
    st.subheader("Required Upload Format")
    st.write("Required columns: `comment_text`, `rating_score`")
    st.write("Optional columns: `issue_category`, `resolution_status`")

if data_choice == "Use sample CX data":
    data_path = "data/sample_cx_feedback.csv"
    try:
        raw_df = pd.read_csv(data_path)
    except FileNotFoundError:
        st.error("Sample data not found. Confirm data/sample_cx_feedback.csv exists in the repository.")
        st.stop()
else:
    uploaded_file = st.file_uploader("Upload a customer experience CSV file", type=["csv"])
    if uploaded_file is None:
        st.info("Upload a CSV file or select the sample dataset to begin.")
        st.stop()
    raw_df = pd.read_csv(uploaded_file)

is_valid, missing_cols = validate_columns(raw_df)
if not is_valid:
    st.error(f"Missing required column(s): {', '.join(missing_cols)}")
    st.stop()

df = engineer_trust_risk(raw_df)

tabs = st.tabs([
    "Data Preview",
    "Exploration",
    "Modeling",
    "Predictions",
    "Help",
])

with tabs[0]:
    st.subheader("Dataset Preview")
    st.dataframe(df.head(25), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Avg. Rating", f"{df['rating_score'].mean():.2f}")
    c4.metric("High Trust-Risk Cases", int((df["Trust_Risk"] == "High").sum()))

    st.subheader("Data Quality Checks")
    st.dataframe(
        pd.DataFrame({
            "column": df.columns,
            "missing_values": df.isna().sum().values,
            "data_type": df.dtypes.astype(str).values,
        }),
        use_container_width=True,
    )

with tabs[1]:
    st.subheader("Trust-Risk Exploration")

    risk_counts = df["Trust_Risk"].value_counts().reset_index()
    risk_counts.columns = ["Trust_Risk", "Count"]
    fig = px.bar(risk_counts, x="Trust_Risk", y="Count", title="Trust-Risk Distribution")
    st.plotly_chart(fig, use_container_width=True)

    if "issue_category" in df.columns:
        fig2 = px.histogram(
            df,
            x="issue_category",
            color="Trust_Risk",
            barmode="group",
            title="Trust Risk by Issue Category",
        )
        st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.box(
        df,
        x="Trust_Risk",
        y="rating_score",
        title="Rating Score by Trust-Risk Level",
    )
    st.plotly_chart(fig3, use_container_width=True)

with tabs[2]:
    st.subheader("Model Training and Evaluation")

    if df["Trust_Risk"].nunique() < 2:
        st.warning("At least two trust-risk classes are required for model training.")
        st.stop()

    categorical_cols = [col for col in OPTIONAL_COLUMNS if col in df.columns]
    features = ["comment_clean", "rating_score", "trust_keyword_count"] + categorical_cols
    target = "Trust_Risk"

    X = df[features]
    y = df[target]

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=stratify
    )

    pipeline = build_pipeline(model_name, categorical_cols)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "model": model_name,
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision_weighted": round(precision_score(y_test, preds, average="weighted", zero_division=0), 4),
        "recall_weighted": round(recall_score(y_test, preds, average="weighted", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_test, preds, average="weighted", zero_division=0), 4),
    }

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", metrics["accuracy"])
    m2.metric("Precision", metrics["precision_weighted"])
    m3.metric("Recall", metrics["recall_weighted"])
    m4.metric("F1 Score", metrics["f1_weighted"])

    st.subheader("Classification Report")
    st.text(classification_report(y_test, preds, zero_division=0))

    cm = confusion_matrix(y_test, preds, labels=sorted(y.unique()))
    cm_df = pd.DataFrame(cm, index=sorted(y.unique()), columns=sorted(y.unique()))
    fig4 = px.imshow(cm_df, text_auto=True, title="Confusion Matrix")
    st.plotly_chart(fig4, use_container_width=True)

    try:
        cv_scores = cross_val_score(pipeline, X, y, cv=3, scoring="f1_weighted")
        st.info(f"3-Fold Cross-Validation F1: {cv_scores.mean():.3f}")
    except Exception as exc:
        st.warning(f"Cross-validation could not be completed: {exc}")

    st.session_state["trained_pipeline"] = pipeline
    st.session_state["features"] = features
    st.session_state["metrics"] = metrics

with tabs[3]:
    st.subheader("Trust-Risk Predictions")

    categorical_cols = [col for col in OPTIONAL_COLUMNS if col in df.columns]
    features = ["comment_clean", "rating_score", "trust_keyword_count"] + categorical_cols

    if "trained_pipeline" not in st.session_state:
        pipeline = build_pipeline(model_name, categorical_cols)
        pipeline.fit(df[features], df["Trust_Risk"])
        st.session_state["trained_pipeline"] = pipeline
        st.session_state["features"] = features
        st.session_state["metrics"] = {"model": model_name}

    results_df = df.copy()
    results_df["Predicted_Trust_Risk"] = st.session_state["trained_pipeline"].predict(df[features])
    st.dataframe(
        results_df[["comment_text", "rating_score", "Trust_Risk", "Predicted_Trust_Risk", "trust_risk_score"]],
        use_container_width=True,
    )

    report_bytes = download_report(results_df, st.session_state.get("metrics", {"model": model_name}))
    st.download_button(
        "Download Excel Report",
        data=report_bytes,
        file_name="predictive_trust_monitoring_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

with tabs[4]:
    st.subheader("Help and Documentation")
    st.markdown(
        """
        This application identifies potential trust-risk signals in customer experience feedback.

        Required CSV columns:
        - `comment_text`: Open-ended customer feedback text
        - `rating_score`: Numeric customer rating, preferably 1 through 5

        Optional CSV columns:
        - `issue_category`: Category of the customer issue or journey stage
        - `resolution_status`: Resolved, unresolved, pending, open, or similar status

        Main workflow:
        1. Load the sample dataset or upload a CSV file
        2. Review validation and data quality checks
        3. Explore trust-risk patterns
        4. Select a machine learning algorithm
        5. Review model performance metrics
        6. Download the Excel report

        Available algorithms:
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - Gradient Boosting
        - Linear Support Vector Machine

        Ethical reminder:
        Do not upload files containing customer names, account numbers, addresses,
        Social Security numbers, or other unnecessary personally identifiable information.
        """
    )
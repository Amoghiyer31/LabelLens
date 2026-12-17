# ============================================================
# LABELLENS
# Automated Label Noise Detection and Data Cleaning
# Dark Theme Edition
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import io
import json
import zipfile

from pathlib import Path
from html import escape

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder

from cleanlab.filter import find_label_issues
from threadpoolctl import threadpool_limits


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="LabelLens | Data Quality Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


BASE_DIR = Path(__file__).resolve().parent


COLORS = [
    "#8B5CF6",
    "#2DD4BF",
    "#FBBF24",
    "#FB7185",
    "#60A5FA",
    "#C084FC",
    "#34D399",
    "#F97316"
]


# ============================================================
# DARK THEME CSS
# ============================================================

st.html("""
<style>

.stApp {
    background-color: #0B1120;
}

.block-container {
    max-width: 1500px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

[data-testid="stHeader"] {
    background-color: #0B1120;
}

[data-testid="stSidebar"] {
    background-color: #101827;
    border-right: 1px solid #263247;
}

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 7px;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    padding: 12px;
    border-radius: 10px;
    transition: background-color 0.2s;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background-color: #243149;
}

[data-testid="stSidebar"]
[role="radiogroup"] label:has(input:checked) {
    background-color: #312E81;
}

h1, h2, h3 {
    color: #F1F5F9;
    letter-spacing: -0.5px;
}

.hero {
    background: linear-gradient(
        120deg,
        #172554,
        #312E81,
        #5B21B6
    );

    padding: 42px;
    border-radius: 24px;
    border: 1px solid #514594;
    margin-bottom: 22px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.20);
}

.hero h1 {
    font-size: clamp(32px, 5vw, 52px);
    font-weight: 800;
    color: #FFFFFF;
    margin: 10px 0;
}

.hero p {
    font-size: 17px;
    line-height: 1.8;
    color: #DDD6FE;
    max-width: 750px;
}

.hero-tag {
    color: #C4B5FD;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 700;
}

.feature-card {
    background: #151F32;
    border: 1px solid #293550;
    border-radius: 18px;
    padding: 24px;
    min-height: 200px;
    margin-bottom: 16px;
    transition: all 0.25s ease;
}

.feature-card:hover {
    transform: translateY(-4px);
    border-color: #8B5CF6;
    box-shadow: 0 8px 25px rgba(139,92,246,0.15);
}

.feature-card h3 {
    font-size: 19px;
    color: #F8FAFC;
    margin-top: 12px;
    margin-bottom: 10px;
}

.feature-card p {
    font-size: 15px;
    color: #A8B6CC;
    line-height: 1.65;
    overflow-wrap: anywhere;
}

.feature-icon {
    font-size: 30px;
}

[data-testid="stMetric"] {
    background-color: #151F32;
    padding: 21px;
    border-radius: 17px;
    border: 1px solid #293550;
    box-shadow: 0 4px 15px rgba(0,0,0,0.10);
    transition: border-color 0.2s;
}

[data-testid="stMetric"]:hover {
    border-color: #8B5CF6;
}

[data-testid="stMetricValue"] {
    color: #C4B5FD;
    font-weight: 700;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}

.stButton > button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
    transition: all 0.2s;
}

.stButton > button:hover {
    border-color: #A78BFA;
    transform: translateY(-1px);
}

.stDownloadButton > button {
    border-radius: 10px;
    min-height: 44px;
    font-weight: 600;
}

.article-card {
    background-color: #151F32;
    border: 1px solid #334155;
    border-left: 4px solid #8B5CF6;
    padding: 26px;
    border-radius: 16px;
    color: #E2E8F0;
    font-size: 17px;
    line-height: 1.8;
    margin-bottom: 20px;
    overflow-wrap: anywhere;
    white-space: pre-wrap;
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -1px;
}

.brand-subtitle {
    color: #94A3B8;
    font-size: 13px;
    margin-top: 6px;
}

.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding: 24px 0;
    border-top: 1px solid #293550;
    margin-top: 40px;
}

hr {
    border-color: #293550;
}

/* ========================================= */
/* DARK THEME TEXT VISIBILITY FIX           */
/* ========================================= */

/* Main application */
.stApp {
    color: #F8FAFC !important;
}

/* All main headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #F8FAFC !important;
}

/* Standard markdown text */
[data-testid="stMarkdownContainer"] p {
    color: #E2E8F0 !important;
}

/* Captions and descriptions */
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {
    color: #A8B6CC !important;
}

/* Sidebar text */
[data-testid="stSidebar"] {
    background-color: #101827 !important;
    color: #FFFFFF !important;
}

/* Sidebar navigation labels */
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] label p,
[data-testid="stSidebar"] label span {
    color: #E2E8F0 !important;
    opacity: 1 !important;
}

/* Sidebar captions */
[data-testid="stSidebar"]
[data-testid="stCaptionContainer"] p {
    color: #A8B6CC !important;
}

/* Selected navigation item */
[data-testid="stSidebar"]
[role="radiogroup"] label:has(input:checked) {
    background-color: #4338CA !important;
    border-radius: 12px;
}

/* Selected navigation text */
[data-testid="stSidebar"]
[role="radiogroup"] label:has(input:checked) p {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

/* Navigation hover */
[data-testid="stSidebar"]
[role="radiogroup"] label:hover {
    background-color: #293550 !important;
}

/* Widget labels */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #E2E8F0 !important;
}

/* Metric labels */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #CBD5E1 !important;
}

/* Metric values */
[data-testid="stMetricValue"] {
    color: #C4B5FD !important;
}

/* Text input fields */
.stTextInput input,
.stTextArea textarea {
    background-color: #151F32 !important;
    color: #F8FAFC !important;
    caret-color: #FFFFFF !important;
}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

/* Standard buttons */
.stButton button[kind="secondary"],
.stDownloadButton button[kind="secondary"] {
    background-color: #1E293B !important;
    color: #FFFFFF !important;
    border: 1px solid #475569 !important;
}

/* Button text */
.stButton button p,
.stDownloadButton button p {
    color: #FFFFFF !important;
}

/* Primary buttons */
.stButton button[kind="primary"],
.stDownloadButton button[kind="primary"] {
    background-color: #6D28D9 !important;
    color: #FFFFFF !important;
    border: none !important;
}

/* Expandable sections */
[data-testid="stExpander"] {
    background-color: #151F32 !important;
    border-color: #334155 !important;
}

[data-testid="stExpander"] summary p {
    color: #F1F5F9 !important;
}

/* Success messages */
[data-testid="stAlertContentSuccess"] {
    background-color: #064E3B !important;
    color: #A7F3D0 !important;
}

[data-testid="stAlertContentSuccess"] p {
    color: #A7F3D0 !important;
}

/* Information messages */
[data-testid="stAlertContentInfo"] {
    background-color: #172554 !important;
    color: #BFDBFE !important;
}

[data-testid="stAlertContentInfo"] p {
    color: #BFDBFE !important;
}

/* Warning messages */
[data-testid="stAlertContentWarning"] {
    background-color: #451A03 !important;
    color: #FDE68A !important;
}

[data-testid="stAlertContentWarning"] p {
    color: #FDE68A !important;
}

/* Error messages */
[data-testid="stAlertContentError"] {
    background-color: #450A0A !important;
    color: #FECACA !important;
}

[data-testid="stAlertContentError"] p {
    color: #FECACA !important;
}

/* Top navigation */
[data-testid="stHeader"] {
    background-color: #0B1120 !important;
    color: #FFFFFF !important;
}

[data-testid="stHeader"] button {
    color: #FFFFFF !important;
}

/* Dividers */
hr {
    border-color: #334155 !important;
}

/* Feature cards */
.feature-card h3 {
    color: #FFFFFF !important;
}

.feature-card p {
    color: #B6C3D8 !important;
}

/* Homepage banner */
.hero h1 {
    color: #FFFFFF !important;
}

.hero p {
    color: #E0E7FF !important;
}

/* Footer */
.footer {
    color: #94A3B8 !important;
}

</style>
""")


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource
def load_model():

    model_path = (
        BASE_DIR / "models" / "news_classifier.joblib"
    )

    category_path = (
        BASE_DIR / "models" / "categories.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "news_classifier.joblib is missing."
        )

    if not category_path.exists():
        raise FileNotFoundError(
            "categories.joblib is missing."
        )

    model = joblib.load(model_path)

    categories = joblib.load(category_path)

    return model, np.asarray(categories)


# ============================================================
# CSV LOADING
# ============================================================

@st.cache_data
def read_csv_file(path, modified_time):

    return pd.read_csv(path)


def load_csv(folder, filename):

    path = BASE_DIR / folder / filename

    if not path.exists():
        return pd.DataFrame()

    try:

        return read_csv_file(
            str(path),
            path.stat().st_mtime_ns
        )

    except Exception as error:

        st.warning(
            f"Unable to read {filename}: {error}"
        )

        return pd.DataFrame()


model_results = load_csv(
    "reports",
    "model_results.csv"
)

detection_results = load_csv(
    "reports",
    "detection_results.csv"
)

default_dataset = load_csv(
    "datasets",
    "noisy_dataset.csv"
)

default_audit = load_csv(
    "reports",
    "audit_report.csv"
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def csv_bytes(dataframe):

    return dataframe.to_csv(
        index=False
    ).encode("utf-8-sig")


def style_chart(fig):

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor="#151F32",

        plot_bgcolor="#151F32",

        font=dict(
            family="Arial",
            size=13,
            color="#CBD5E1"
        ),

        title_font=dict(
            size=18,
            color="#F8FAFC"
        ),

        margin=dict(
            l=25,
            r=25,
            t=70,
            b=35
        ),

        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#CBD5E1")
        ),

        hoverlabel=dict(
            bgcolor="#1E293B",
            font_color="#FFFFFF"
        )
    )

    fig.update_xaxes(
        gridcolor="#293550",
        zerolinecolor="#475569"
    )

    fig.update_yaxes(
        gridcolor="#293550",
        zerolinecolor="#475569"
    )

    return fig


def show_chart(fig):

    st.plotly_chart(
        style_chart(fig),
        width="stretch",
        theme=None
    )


def feature_card(icon, title, description):

    st.html(f"""
    <div class="feature-card">
        <div class="feature-icon">{escape(icon)}</div>
        <h3>{escape(title)}</h3>
        <p>{escape(description)}</p>
    </div>
    """)


# ============================================================
# VALIDATE SAVED AUDIT REPORT
# ============================================================

def get_default_audit():

    required_columns = {

        "Article ID",
        "Article",
        "Assigned Label",
        "Suggested Label",
        "Assigned Confidence",
        "Suggested Confidence",
        "Suspicion Score",
        "Custom Flag",
        "Cleanlab Flag",
        "Needs Review",
        "Both Detectors"

    }

    if default_dataset.empty or default_audit.empty:
        return None

    if not {"text", "label"}.issubset(
        default_dataset.columns
    ):
        return None

    if not required_columns.issubset(
        default_audit.columns
    ):
        return None

    if len(default_dataset) != len(default_audit):
        return None

    same_articles = np.array_equal(

        default_dataset["text"].astype(str).to_numpy(),

        default_audit["Article"].astype(str).to_numpy()

    )

    same_labels = np.array_equal(

        default_dataset["label"].astype(str).to_numpy(),

        default_audit["Assigned Label"].astype(str).to_numpy()

    )

    if not same_articles or not same_labels:
        return None

    result = default_audit.copy()

    boolean_columns = [

        "Custom Flag",
        "Cleanlab Flag",
        "Needs Review",
        "Both Detectors"

    ]

    for column in boolean_columns:

        if not pd.api.types.is_bool_dtype(result[column]):

            result[column] = (

                result[column]
                .astype(str)
                .str.strip()
                .str.lower()
                .map({

                    "true": True,
                    "false": False,
                    "1": True,
                    "0": False

                })

            )

            if result[column].isna().any():
                return None

            result[column] = result[column].astype(bool)

    confidence_columns = [

        "Assigned Confidence",
        "Suggested Confidence",
        "Suspicion Score"

    ]

    for column in confidence_columns:

        result[column] = pd.to_numeric(
            result[column],
            errors="coerce"
        )

        if not result[column].between(0, 1).all():
            return None

    return result


# ============================================================
# SESSION STATE
# ============================================================

def initialize_dataset(dataframe, name, audit_data=None):

    data = dataframe.reset_index(drop=True).copy()

    data["text"] = data["text"].astype(str)

    data["label"] = data["label"].astype(str)

    st.session_state.dataset = data

    st.session_state.dataset_name = name

    st.session_state.audit = (

        audit_data.reset_index(drop=True).copy()

        if audit_data is not None

        else None

    )

    st.session_state.reviewed_data = data.copy()

    st.session_state.review_history = {}

    st.session_state.review_position = 0

    st.session_state.dataset_version = (

        st.session_state.get(
            "dataset_version", 0
        ) + 1

    )

    st.session_state.detection_settings = None


if "dataset" not in st.session_state:

    if {"text", "label"}.issubset(
        default_dataset.columns
    ):

        initialize_dataset(

            default_dataset,

            "AG News — Colab Dataset",

            get_default_audit()

        )

    else:

        initialize_dataset(

            pd.DataFrame(
                columns=["text", "label"]
            ),

            "No dataset selected"

        )


def require_dataset():

    if st.session_state.dataset.empty:

        st.warning(
            "Upload a dataset before opening this page."
        )

        st.stop()


def require_audit():

    require_dataset()

    if st.session_state.audit is None:

        st.warning(
            "Run Noise Detection before opening this page."
        )

        st.stop()


# ============================================================
# MACHINE LEARNING PIPELINE
# ============================================================

def build_detector_model():

    return make_pipeline(

        TfidfVectorizer(

            max_features=50000,

            min_df=1,

            sublinear_tf=True

        ),

        LogisticRegression(

            C=4,

            max_iter=400

        )

    )


def detect_noise(dataframe, threshold, folds):

    texts = dataframe["text"].astype(str).to_numpy()

    encoder = LabelEncoder()

    labels = encoder.fit_transform(
        dataframe["label"].astype(str)
    )

    cv = StratifiedKFold(

        n_splits=folds,

        shuffle=True,

        random_state=42

    )

    with threadpool_limits(limits=1):

        probabilities = cross_val_predict(

            build_detector_model(),

            texts,

            labels,

            cv=cv,

            method="predict_proba",

            n_jobs=1

        )

    assigned_confidence = probabilities[

        np.arange(len(labels)),

        labels

    ]

    suggested_labels = np.argmax(
        probabilities,
        axis=1
    )

    suggested_confidence = np.max(
        probabilities,
        axis=1
    )

    custom_flags = assigned_confidence < threshold

    cleanlab_flags = find_label_issues(

        labels=labels,

        pred_probs=probabilities,

        n_jobs=1

    )

    cleanlab_flags = np.asarray(
        cleanlab_flags,
        dtype=bool
    )

    return pd.DataFrame({

        "Article ID": np.arange(len(dataframe)) + 1,

        "Article": texts,

        "Assigned Label":
            encoder.inverse_transform(labels),

        "Suggested Label":
            encoder.inverse_transform(suggested_labels),

        "Assigned Confidence":
            assigned_confidence,

        "Suggested Confidence":
            suggested_confidence,

        "Suspicion Score":
            1 - assigned_confidence,

        "Custom Flag":
            custom_flags,

        "Cleanlab Flag":
            cleanlab_flags,

        "Needs Review":
            custom_flags | cleanlab_flags,

        "Both Detectors":
            custom_flags & cleanlab_flags

    })


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.html("""
    <div class="brand">🔍 LabelLens</div>
    <div class="brand-subtitle">
        Data Quality Intelligence
    </div>
    """)

    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(

        "Navigation",

        [

            "🏠 Home",
            "📊 Dashboard",
            "📁 Upload Dataset",
            "🔍 Noise Detection",
            "✅ Label Review",
            "📈 Analytics",
            "📰 News Classifier",
            "📥 Export"

        ],

        label_visibility="collapsed"

    )

    st.divider()

    st.caption("ACTIVE DATASET")

    st.text(st.session_state.dataset_name)

    st.caption(
        f"{len(st.session_state.dataset):,} articles"
    )

    if st.session_state.audit is not None:

        st.success("Audit available")

    else:

        st.info("Detection pending")

    st.divider()

    st.caption("LabelLens • Version 2.0")

    st.caption("Data-Centric Machine Learning")


df = st.session_state.dataset

audit = st.session_state.audit


# ============================================================
# PAGE 1 — HOME
# ============================================================

if page == "🏠 Home":

    st.html("""
    <div class="hero">
        <div class="hero-tag">
            DATA-CENTRIC MACHINE LEARNING
        </div>
        <h1>LabelLens</h1>
        <p>
            Identify suspicious labels, verify corrections
            and improve your machine learning datasets
            through automated data quality analysis.
        </p>
    </div>
    """)

    st.subheader("AG News experiment")

    st.caption(
        "Results from your trained machine learning models"
    )

    if (
        not model_results.empty
        and {"Model", "Accuracy"}.issubset(
            model_results.columns
        )
    ):

        results = model_results.set_index("Model")

        required_models = {

            "Original",
            "Noisy",
            "Cleanlab Removal"

        }

        if required_models.issubset(results.index):

            original = float(
                results.loc["Original", "Accuracy"]
            )

            noisy = float(
                results.loc["Noisy", "Accuracy"]
            )

            cleaned = float(
                results.loc["Cleanlab Removal", "Accuracy"]
            )

            improvement = (cleaned - noisy) * 100

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Original accuracy",
                f"{original:.2%}"
            )

            c2.metric(
                "Noisy accuracy",
                f"{noisy:.2%}"
            )

            c3.metric(
                "Cleaned accuracy",
                f"{cleaned:.2%}"
            )

            c4.metric(
                "Accuracy recovered",
                f"{improvement:+.2f} pp"
            )

            if original > noisy:

                recovery = (

                    (cleaned - noisy) /
                    (original - noisy)

                ) * 100

                st.success(
                    f"Cleanlab Removal recovered "
                    f"{recovery:.2f}% of the accuracy lost "
                    f"after introducing incorrect labels."
                )

        else:

            st.info(
                "The experiment report is missing expected model names."
            )

    else:

        st.info(
            "Add model_results.csv to the reports folder."
        )

    st.divider()

    st.subheader("Explore the platform")

    st.caption(
        "Tools for inspecting, correcting and evaluating labeled data"
    )

    features = [

        (
            "📁",
            "Upload datasets",
            "Import labeled CSV files, inspect columns "
            "and validate your dataset."
        ),

        (
            "🔍",
            "Detect label noise",
            "Identify potentially incorrect labels using "
            "Cleanlab and a custom confidence detector."
        ),

        (
            "✅",
            "Review corrections",
            "Verify model suggestions and manually correct "
            "questionable labels."
        ),

        (
            "📈",
            "Analyze performance",
            "Compare model accuracy and detector performance "
            "with interactive visualizations."
        ),

        (
            "📰",
            "Classify news",
            "Predict article categories with your trained "
            "machine learning classifier."
        ),

        (
            "📥",
            "Export clean data",
            "Download cleaned datasets, detection reports "
            "and review history."
        )

    ]

    for start in range(0, len(features), 3):

        columns = st.columns(3)

        for column, item in zip(
            columns,
            features[start:start + 3]
        ):

            with column:

                feature_card(*item)

    st.divider()

    st.subheader("How LabelLens works")

    steps = st.columns(5)

    steps[0].info("01 · Upload data")

    steps[1].info("02 · Predict labels")

    steps[2].info("03 · Detect errors")

    steps[3].info("04 · Review labels")

    steps[4].info("05 · Export data")

    with st.expander("Technology behind LabelLens"):

        st.markdown(
            """
            - **TF-IDF** converts text into numerical features.
            - **Logistic Regression** predicts category probabilities.
            - **Cross-validation** generates out-of-fold predictions.
            - **Custom detection** flags low-confidence labels.
            - **Cleanlab** estimates potential label errors.
            - **Human review** enables manual verification.
            """
        )


# ============================================================
# PAGE 2 — DASHBOARD
# ============================================================

elif page == "📊 Dashboard":

    require_dataset()

    st.title("Dataset Dashboard")

    st.caption(st.session_state.dataset_name)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total articles",
        f"{len(df):,}"
    )

    c2.metric(
        "Categories",
        df["label"].nunique()
    )

    c3.metric(
        "Duplicate texts",
        int(df["text"].duplicated().sum())
    )

    if audit is not None:

        flagged = int(
            audit["Needs Review"].sum()
        )

        c4.metric(
            "Needs review",
            f"{flagged:,}"
        )

    else:

        c4.metric(
            "Needs review",
            "Pending"
        )

    st.divider()

    left, right = st.columns(2)

    with left:

        counts = (

            df["label"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Count")

        )

        fig = px.bar(

            counts,

            x="Category",

            y="Count",

            color="Category",

            text="Count",

            color_discrete_sequence=COLORS,

            title="Category distribution"

        )

        fig.update_layout(
            showlegend=False
        )

        show_chart(fig)

    with right:

        if audit is not None:

            quality = pd.DataFrame({

                "Status": [
                    "Flagged",
                    "Unflagged"
                ],

                "Count": [
                    flagged,
                    len(df) - flagged
                ]

            })

            fig = px.pie(

                quality,

                names="Status",

                values="Count",

                hole=0.68,

                color_discrete_sequence=[
                    "#FB7185",
                    "#2DD4BF"
                ],

                title="Dataset review status"

            )

            fig.update_traces(
                textinfo="percent+label"
            )

            fig.add_annotation(

                text=f"{len(df):,}",

                x=0.5,

                y=0.5,

                font_size=25,

                font_color="#FFFFFF",

                showarrow=False

            )

            show_chart(fig)

        else:

            lengths = df["text"].str.split().str.len()

            fig = px.histogram(

                x=lengths,

                title="Article length distribution",

                labels={"x": "Words"},

                color_discrete_sequence=["#8B5CF6"]

            )

            show_chart(fig)

    if audit is not None:

        st.subheader("Label quality indicators")

        a1, a2, a3 = st.columns(3)

        a1.metric(

            "Flagged percentage",

            f"{audit['Needs Review'].mean():.2%}"

        )

        a2.metric(

            "Average label confidence",

            f"{audit['Assigned Confidence'].mean():.2%}"

        )

        a3.metric(

            "Articles processed",

            len(st.session_state.review_history)

        )

        st.caption(
            "An automated flag indicates a potential error "
            "that should be investigated."
        )

    st.divider()

    st.subheader("Dataset explorer")

    search = st.text_input(

        "Search articles",

        placeholder="Search for words or phrases..."

    )

    selected_categories = st.multiselect(

        "Filter by category",

        sorted(
            df["label"].astype(str).unique().tolist()
        )

    )

    filtered = df.copy()

    if search:

        filtered = filtered[

            filtered["text"].str.contains(

                search,

                case=False,

                regex=False,

                na=False

            )

        ]

    if selected_categories:

        filtered = filtered[

            filtered["label"].isin(
                selected_categories
            )

        ]

    st.caption(
        f"{len(filtered):,} matching articles"
    )

    st.dataframe(

        filtered,

        width="stretch",

        hide_index=True,

        height=420

    )


# ============================================================
# PAGE 3 — UPLOAD DATASET
# ============================================================

elif page == "📁 Upload Dataset":

    st.title("Upload Dataset")

    st.caption(
        "Import a labeled CSV dataset for quality analysis."
    )

    st.info(
        "Each category requires at least two examples. "
        "Larger datasets generally produce more reliable predictions."
    )

    sample_data = pd.DataFrame({

        "text": [

            "India wins cricket tournament",
            "Football team wins championship",
            "Tennis player wins the final",
            "Stock market reaches new highs",
            "Company announces quarterly earnings",
            "Bank reports record profits",
            "New smartphone processor launched",
            "Researchers develop faster computers",
            "Software company announces new AI model"

        ],

        "label": [

            "Sports",
            "Sports",
            "Sports",
            "Business",
            "Business",
            "Business",
            "Technology",
            "Technology",
            "Technology"

        ]

    })

    with st.expander("Expected CSV format"):

        st.dataframe(

            sample_data,

            width="stretch",

            hide_index=True

        )

        st.download_button(

            "Download example CSV",

            csv_bytes(sample_data),

            "sample_dataset.csv",

            "text/csv"

        )

    uploaded = st.file_uploader(

        "Choose your CSV file",

        type=["csv"]

    )

    if uploaded is not None:

        try:

            upload_df = pd.read_csv(

                io.BytesIO(uploaded.getvalue()),

                dtype=str,

                keep_default_na=False

            )

            if upload_df.empty:

                st.error("The uploaded dataset is empty.")

                st.stop()

            if len(upload_df.columns) < 2:

                st.error(
                    "At least two columns are required."
                )

                st.stop()

            st.subheader("Dataset preview")

            st.dataframe(

                upload_df.head(10),

                width="stretch",

                hide_index=True

            )

            columns = upload_df.columns.tolist()

            col1, col2 = st.columns(2)

            text_col = col1.selectbox(

                "Text column",

                columns,

                index=columns.index("text")
                if "text" in columns else 0

            )

            label_col = col2.selectbox(

                "Label column",

                columns,

                index=columns.index("label")
                if "label" in columns else 1

            )

            if text_col == label_col:

                st.warning(
                    "Select two different columns."
                )

                st.stop()

            selected = pd.DataFrame({

                "text": upload_df[text_col].str.strip(),

                "label": upload_df[label_col].str.strip()

            })

            blank_rows = (

                selected["text"].eq("") |

                selected["label"].eq("")

            )

            m1, m2, m3, m4 = st.columns(4)

            m1.metric(
                "Rows",
                f"{len(selected):,}"
            )

            m2.metric(
                "Categories",
                selected["label"].nunique()
            )

            m3.metric(
                "Blank rows",
                int(blank_rows.sum())
            )

            m4.metric(
                "Duplicate texts",
                int(selected["text"].duplicated().sum())
            )

            valid = True

            if blank_rows.any():

                st.error(
                    "Correct blank text or label values before importing."
                )

                valid = False

            if selected["label"].nunique() < 2:

                st.error(
                    "At least two categories are required."
                )

                valid = False

            if selected["label"].value_counts().min() < 2:

                st.error(
                    "Each category must have at least two examples."
                )

                valid = False

            if selected["text"].duplicated().any():

                st.warning(
                    "Duplicate texts were found. "
                    "These may affect detection reliability."
                )

            if valid:

                st.success("Dataset validation passed.")

                st.caption(
                    "Only the selected text and label columns "
                    "will be retained. Importing a new dataset "
                    "resets the current review session."
                )

                if st.button(

                    "Import dataset",

                    type="primary"

                ):

                    initialize_dataset(

                        selected,

                        uploaded.name

                    )

                    st.success(
                        "Dataset imported. Open Noise Detection."
                    )

        except Exception as error:

            st.error(
                f"Unable to read the CSV file: {error}"
            )

    st.divider()

    st.subheader("Original dataset")

    if st.button("Restore AG News dataset"):

        if (
            not default_dataset.empty
            and {"text", "label"}.issubset(
                default_dataset.columns
            )
        ):

            initialize_dataset(

                default_dataset,

                "AG News — Colab Dataset",

                get_default_audit()

            )

            st.success("AG News dataset restored.")

        else:

            st.error(
                "The original noisy_dataset.csv was not found."
            )


# ============================================================
# PAGE 4 — NOISE DETECTION
# ============================================================

elif page == "🔍 Noise Detection":

    require_dataset()

    st.title("Noise Detection")

    st.caption(
        "Identify suspicious labels using machine learning."
    )

    col1, col2 = st.columns(2)

    threshold = col1.slider(

        "Confidence threshold",

        min_value=0.01,

        max_value=0.90,

        value=0.20,

        step=0.01

    )

    minimum_count = int(
        df["label"].value_counts().min()
    )

    max_folds = min(10, minimum_count)

    if max_folds < 2:

        st.error(
            "Insufficient examples for cross-validation."
        )

        st.stop()

    folds = col2.selectbox(

        "Cross-validation folds",

        list(range(2, max_folds + 1)),

        index=min(5, max_folds) - 2

    )

    with st.expander("Understand detection settings"):

        st.markdown(
            """
            **Confidence threshold**

            The custom detector flags examples whose assigned
            category probability falls below this value.

            **Cross-validation folds**

            Each article is evaluated by a model trained on
            other articles.

            **Cleanlab**

            Cleanlab independently estimates likely label errors
            using the same out-of-fold probabilities.
            """
        )

    st.info(
        f"Analyzing {len(df):,} articles across "
        f"{df['label'].nunique()} categories."
    )

    if st.session_state.review_history:

        st.warning(
            "Running detection again resets review decisions. "
            "Export your decisions first if you want to keep them."
        )

    if st.button(

        "Run noise detection",

        type="primary",

        width="stretch"

    ):

        try:

            with st.spinner(
                "Training models and identifying suspicious labels..."
            ):

                result = detect_noise(

                    df,

                    threshold,

                    folds

                )

                current_name = st.session_state.dataset_name

                initialize_dataset(

                    df,

                    current_name,

                    result

                )

                st.session_state.detection_settings = {

                    "threshold": threshold,

                    "folds": folds

                }

                audit = result

            st.success(
                "Noise detection completed successfully."
            )

        except Exception as error:

            st.error(
                f"Detection failed: {error}"
            )

    if audit is not None:

        st.divider()

        st.subheader("Detection results")

        settings = st.session_state.detection_settings

        if settings:

            st.caption(
                f"Threshold {settings['threshold']:.2f} "
                f"• {settings['folds']} folds"
            )

        else:

            st.caption(
                "Displaying your saved Colab audit."
            )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Custom detector",

            int(audit["Custom Flag"].sum())

        )

        c2.metric(

            "Cleanlab",

            int(audit["Cleanlab Flag"].sum())

        )

        c3.metric(

            "Both detectors",

            int(audit["Both Detectors"].sum())

        )

        c4.metric(

            "Unique flags",

            int(audit["Needs Review"].sum())

        )

        left, right = st.columns(2)

        with left:

            chart_data = audit.copy()

            chart_data["Status"] = np.where(

                chart_data["Needs Review"],

                "Flagged",

                "Unflagged"

            )

            fig = px.histogram(

                chart_data,

                x="Assigned Confidence",

                nbins=40,

                color="Status",

                title="Label confidence distribution",

                color_discrete_map={

                    "Flagged": "#FB7185",

                    "Unflagged": "#8B5CF6"

                }

            )

            show_chart(fig)

        with right:

            detector_counts = pd.DataFrame({

                "Detector": [

                    "Custom",

                    "Cleanlab",

                    "Both"

                ],

                "Articles": [

                    int(audit["Custom Flag"].sum()),

                    int(audit["Cleanlab Flag"].sum()),

                    int(audit["Both Detectors"].sum())

                ]

            })

            fig = px.bar(

                detector_counts,

                x="Detector",

                y="Articles",

                color="Detector",

                text="Articles",

                title="Flagged articles",

                color_discrete_sequence=COLORS

            )

            fig.update_layout(
                showlegend=False
            )

            show_chart(fig)

        st.subheader("Suspicious articles")

        method = st.selectbox(

            "Filter by detection method",

            [

                "Needs Review",
                "Custom Flag",
                "Cleanlab Flag",
                "Both Detectors"

            ]

        )

        suspicious = audit[

            audit[method]

        ].sort_values(

            "Suspicion Score",

            ascending=False

        )

        st.caption(
            f"{len(suspicious):,} articles found"
        )

        st.dataframe(

            suspicious,

            width="stretch",

            hide_index=True,

            height=450

        )

        st.download_button(

            "Download detection report",

            csv_bytes(suspicious),

            "detection_report.csv",

            "text/csv"

        )


# ============================================================
# PAGE 5 — LABEL REVIEW
# ============================================================

elif page == "✅ Label Review":

    require_audit()

    st.title("Label Review")

    st.caption(
        "Review suspicious articles and verify their categories."
    )

    queue = audit[

        audit["Needs Review"]

    ].sort_values(

        "Suspicion Score",

        ascending=False

    ).index.tolist()

    position = st.session_state.review_position

    total = len(queue)

    history = st.session_state.review_history

    if total == 0:

        st.success("No suspicious articles were found.")

        st.stop()

    changed_count = int(

        (

            st.session_state.reviewed_data["label"]

            != df["label"]

        ).sum()

    )

    skipped_count = sum(

        item["Action"] == "Skipped"

        for item in history.values()

    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("In queue", total)

    c2.metric("Processed", len(history))

    c3.metric("Labels changed", changed_count)

    c4.metric("Skipped", skipped_count)

    st.progress(
        min(len(history) / total, 1.0)
    )

    st.divider()

    if position >= total:

        st.success(
            "All articles in the queue have been processed."
        )

        st.info(
            "Open Export to download your reviewed dataset."
        )

        if st.button("Return to first article"):

            st.session_state.review_position = 0

            st.rerun()

    else:

        i = queue[position]

        row = audit.loc[i]

        st.subheader(
            f"Article {position + 1} of {total}"
        )

        article_text = escape(
            str(row["Article"])
        )

        st.html(
            f'<div class="article-card">{article_text}</div>'
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Assigned label",

            str(row["Assigned Label"])

        )

        c2.metric(

            "Suggested label",

            str(row["Suggested Label"])

        )

        c3.metric(

            "Suggestion confidence",

            f"{row['Suggested Confidence']:.2%}"

        )

        st.write(
            f"Assigned confidence: "
            f"{row['Assigned Confidence']:.2%}"
        )

        st.write(
            f"Suspicion score: "
            f"{row['Suspicion Score']:.2%}"
        )

        st.progress(

            float(

                np.clip(
                    row["Suspicion Score"],
                    0,
                    1
                )

            )

        )

        if row["Both Detectors"]:

            st.warning(
                "Both detectors flagged this article."
            )

        elif row["Cleanlab Flag"]:

            st.info(
                "Cleanlab flagged this article."
            )

        else:

            st.info(
                "The custom detector flagged this article."
            )

        available_labels = sorted(

            df["label"].astype(str).unique().tolist()

        )

        current_label = str(

            st.session_state.reviewed_data.loc[
                i,
                "label"
            ]

        )

        default_index = (

            available_labels.index(current_label)

            if current_label in available_labels

            else 0

        )

        manual_label = st.selectbox(

            "Select a category manually",

            available_labels,

            index=default_index,

            key=(
                f"manual_"
                f"{st.session_state.dataset_version}_{i}"
            )

        )

        def record_decision(action, label):

            st.session_state.reviewed_data.loc[
                i,
                "label"
            ] = str(label)

            st.session_state.review_history[i] = {

                "Article ID": row["Article ID"],

                "Assigned Label": row["Assigned Label"],

                "Suggested Label": row["Suggested Label"],

                "Final Label": str(label),

                "Action": action

            }

            st.session_state.review_position += 1

            st.rerun()

        b1, b2, b3, b4 = st.columns(4)

        if b1.button(

            "✓ Accept suggestion",

            type="primary",

            width="stretch"

        ):

            record_decision(

                "Accepted",

                row["Suggested Label"]

            )

        if b2.button(

            "Keep assigned",

            width="stretch"

        ):

            record_decision(

                "Kept",

                row["Assigned Label"]

            )

        if b3.button(

            "Change label",

            width="stretch"

        ):

            record_decision(

                "Changed",

                manual_label

            )

        if b4.button(

            "Skip",

            width="stretch"

        ):

            record_decision(

                "Skipped",

                current_label

            )

        if position > 0:

            if st.button("← Previous article"):

                st.session_state.review_position -= 1

                st.rerun()

    st.divider()

    st.subheader("Review history")

    if history:

        history_df = pd.DataFrame(
            list(history.values())
        )

        st.dataframe(

            history_df,

            width="stretch",

            hide_index=True

        )

        st.download_button(

            "Download review history",

            csv_bytes(history_df),

            "review_history.csv",

            "text/csv"

        )

    else:

        st.info(
            "No review decisions recorded yet."
        )


# ============================================================
# PAGE 6 — ANALYTICS
# ============================================================

elif page == "📈 Analytics":

    st.title("Experiment Analytics")

    st.caption(
        "Your original AG News classification and detection results."
    )

    required_columns = {

        "Model",

        "Accuracy",

        "Improvement (pp)"

    }

    if model_results.empty:

        st.warning(
            "model_results.csv was not found."
        )

    elif not required_columns.issubset(
        model_results.columns
    ):

        st.warning(
            "The model report is missing expected columns."
        )

    else:

        chart_df = model_results.copy()

        chart_df["Accuracy (%)"] = (

            chart_df["Accuracy"] * 100

        )

        cleaned_models = chart_df[

            ~chart_df["Model"].isin([

                "Original",

                "Noisy"

            ])

        ].copy()

        if not cleaned_models.empty:

            best = cleaned_models.loc[

                cleaned_models["Accuracy"].idxmax()

            ]

            st.success(
                f"Best performing cleaning strategy: "
                f"{best['Model']}"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(

                "Best cleaned accuracy",

                f"{best['Accuracy']:.2%}"

            )

            c2.metric(

                "Accuracy improvement",

                f"{best['Improvement (pp)']:+.2f} pp"

            )

            c3.metric(

                "Models compared",

                len(chart_df)

            )

        st.divider()

        fig = px.bar(

            chart_df,

            x="Model",

            y="Accuracy (%)",

            color="Model",

            text_auto=".2f",

            color_discrete_sequence=COLORS,

            title="Classification accuracy comparison"

        )

        fig.update_layout(

            showlegend=False,

            yaxis_range=[0, 100],

            height=480

        )

        show_chart(fig)

        if not cleaned_models.empty:

            improvement_df = cleaned_models.copy()

            improvement_df["Direction"] = np.where(

                improvement_df["Improvement (pp)"] >= 0,

                "Increase",

                "Decrease"

            )

            fig = px.bar(

                improvement_df,

                x="Improvement (pp)",

                y="Model",

                orientation="h",

                text_auto=".2f",

                color="Direction",

                color_discrete_map={

                    "Increase": "#2DD4BF",

                    "Decrease": "#FB7185"

                },

                title="Accuracy improvement after cleaning"

            )

            show_chart(fig)

        available_metrics = [

            metric for metric in [

                "Precision",

                "Recall",

                "Macro F1"

            ]

            if metric in chart_df.columns

        ]

        if available_metrics:

            metric_df = chart_df.melt(

                id_vars="Model",

                value_vars=available_metrics,

                var_name="Metric",

                value_name="Score"

            )

            fig = px.bar(

                metric_df,

                x="Model",

                y="Score",

                color="Metric",

                barmode="group",

                title="Classification metrics",

                color_discrete_sequence=COLORS

            )

            fig.update_layout(

                yaxis_range=[0, 1.05]

            )

            show_chart(fig)

        st.subheader("Model performance report")

        st.dataframe(

            model_results.round(4),

            width="stretch",

            hide_index=True

        )

    if not detection_results.empty:

        st.divider()

        st.subheader("Detector comparison")

        detector_columns = {

            "Detector",

            "Precision",

            "Recall",

            "F1 Score"

        }

        if detector_columns.issubset(
            detection_results.columns
        ):

            metrics = detection_results.melt(

                id_vars="Detector",

                value_vars=[

                    "Precision",

                    "Recall",

                    "F1 Score"

                ],

                var_name="Metric",

                value_name="Score"

            )

            fig = px.bar(

                metrics,

                x="Detector",

                y="Score",

                color="Metric",

                barmode="group",

                text_auto=".3f",

                title="Precision, recall and F1 score",

                color_discrete_sequence=COLORS

            )

            fig.update_layout(

                yaxis_range=[0, 1.1]

            )

            show_chart(fig)

        st.dataframe(

            detection_results.round(4),

            width="stretch",

            hide_index=True

        )

    st.info(
        "These metrics belong to the original controlled "
        "AG News experiment. Custom datasets require verified "
        "reference labels to calculate detection accuracy."
    )


# ============================================================
# PAGE 7 — NEWS CLASSIFIER
# ============================================================

elif page == "📰 News Classifier":

    st.title("News Classifier")

    st.caption(
        "Predict news categories using your trained "
        "Cleanlab Removal model."
    )

    try:

        model, categories = load_model()

    except Exception as error:

        st.error(
            f"Unable to load the trained model: {error}"
        )

        st.info(
            "Check news_classifier.joblib and categories.joblib "
            "inside the models folder."
        )

        st.stop()

    st.success(
        "Trained classification model loaded successfully."
    )

    examples = {

        "Custom article": "",

        "Sports":
            "India wins the international cricket tournament "
            "after defeating Australia in the final.",

        "Business":
            "Stock markets rise following strong quarterly "
            "earnings and increased investor confidence.",

        "Technology":
            "Microsoft announces a new artificial intelligence "
            "processor for high-performance computers.",

        "World":
            "The United Nations announces international "
            "peace negotiations between several countries."

    }

    example = st.selectbox(

        "Choose an example or enter your own article",

        list(examples.keys())

    )

    article = st.text_area(

        "News article",

        value=examples[example],

        height=190,

        placeholder="Enter your news article here...",

        key=f"classifier_{example}"

    )

    if st.button(

        "Predict category",

        type="primary",

        width="stretch"

    ):

        if article.strip():

            try:

                prediction = int(

                    model.predict([article])[0]

                )

                probabilities = model.predict_proba(

                    [article]

                )[0]

                class_ids = np.asarray(

                    model.classes_,

                    dtype=int

                )

                probability_categories = categories[
                    class_ids
                ]

                prediction_position = int(

                    np.where(
                        class_ids == prediction
                    )[0][0]

                )

                confidence = float(

                    probabilities[prediction_position]

                )

                c1, c2 = st.columns(2)

                c1.metric(

                    "Predicted category",

                    str(categories[prediction])

                )

                c2.metric(

                    "Model confidence",

                    f"{confidence:.2%}"

                )

                st.progress(

                    float(
                        np.clip(confidence, 0, 1)
                    )

                )

                probability_df = pd.DataFrame({

                    "Category": probability_categories,

                    "Probability (%)": probabilities * 100

                })

                probability_df = probability_df.sort_values(

                    "Probability (%)",

                    ascending=True

                )

                fig = px.bar(

                    probability_df,

                    x="Probability (%)",

                    y="Category",

                    orientation="h",

                    color="Category",

                    text_auto=".2f",

                    range_x=[0, 105],

                    color_discrete_sequence=COLORS,

                    title="Category probabilities"

                )

                fig.update_layout(
                    showlegend=False
                )

                show_chart(fig)

                st.dataframe(

                    probability_df.sort_values(

                        "Probability (%)",

                        ascending=False

                    ).round(2),

                    width="stretch",

                    hide_index=True

                )

                if confidence < 0.50:

                    st.warning(
                        "The classifier is uncertain about this article."
                    )

                st.caption(
                    "Prediction confidence is a model estimate "
                    "and does not guarantee correctness."
                )

            except Exception as error:

                st.error(
                    f"Prediction failed: {error}"
                )

        else:

            st.warning(
                "Please enter a news article."
            )

    st.divider()

    with st.expander("About this model"):

        st.markdown(
            """
            | Property | Details |
            |---|---|
            | Dataset | AG News |
            | Feature extraction | TF-IDF |
            | Classifier | Logistic Regression |
            | Cleaning method | Cleanlab Removal |
            | Categories | 4 |

            Supported categories include World, Sports,
            Business and Science/Technology.
            """
        )


# ============================================================
# PAGE 8 — EXPORT CENTER
# ============================================================

elif page == "📥 Export":

    require_dataset()

    st.title("Export Center")

    st.caption(
        "Download your datasets and label-quality reports."
    )

    st.subheader("Input dataset")

    st.download_button(

        "Download input dataset",

        csv_bytes(df),

        "input_dataset.csv",

        "text/csv"

    )

    if audit is not None:

        st.divider()

        st.subheader("Configure data cleaning")

        strategy = st.radio(

            "Cleaning strategy",

            [

                "Remove flagged rows",

                "Automatically relabel",

                "Use human-reviewed labels"

            ]

        )

        cleaned = df.copy()

        method = "Human review"

        if strategy != "Use human-reviewed labels":

            method = st.selectbox(

                "Detection method",

                [

                    "Cleanlab Flag",

                    "Custom Flag",

                    "Both Detectors",

                    "Needs Review"

                ]

            )

            mask = audit[method].to_numpy(
                dtype=bool
            )

            if strategy == "Remove flagged rows":

                cleaned = cleaned.loc[
                    ~mask
                ].copy()

                st.info(
                    f"{int(mask.sum()):,} flagged articles "
                    "will be removed."
                )

            elif strategy == "Automatically relabel":

                cleaned.loc[mask, "label"] = (

                    audit.loc[
                        mask,
                        "Suggested Label"
                    ].astype(str).to_numpy()

                )

                st.warning(
                    "Automatic corrections may introduce new errors. "
                    "Review important examples before using them."
                )

        else:

            cleaned = (

                st.session_state.reviewed_data.copy()

            )

            st.info(
                "Only human review decisions are applied. "
                "Unreviewed labels remain unchanged."
            )

        changed_labels = int(

            (

                cleaned["label"]

                != df.loc[
                    cleaned.index,
                    "label"
                ]

            ).sum()

        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(

            "Input rows",

            f"{len(df):,}"

        )

        c2.metric(

            "Output rows",

            f"{len(cleaned):,}"

        )

        c3.metric(

            "Removed rows",

            f"{len(df) - len(cleaned):,}"

        )

        c4.metric(

            "Changed labels",

            f"{changed_labels:,}"

        )

        st.subheader("Cleaned dataset preview")

        st.dataframe(

            cleaned.head(50),

            width="stretch",

            hide_index=True

        )

        st.download_button(

            "Download cleaned dataset",

            csv_bytes(cleaned),

            "cleaned_dataset.csv",

            "text/csv",

            type="primary"

        )

        st.divider()

        st.subheader("Audit reports")

        suspicious = audit[

            audit["Needs Review"]

        ].copy()

        col1, col2 = st.columns(2)

        with col1:

            st.download_button(

                "Download complete audit",

                csv_bytes(audit),

                "audit_report.csv",

                "text/csv",

                width="stretch"

            )

        with col2:

            st.download_button(

                "Download suspicious articles",

                csv_bytes(suspicious),

                "suspicious_articles.csv",

                "text/csv",

                width="stretch"

            )

        history_df = pd.DataFrame(

            list(
                st.session_state.review_history.values()
            ),

            columns=[

                "Article ID",

                "Assigned Label",

                "Suggested Label",

                "Final Label",

                "Action"

            ]

        )

        if not history_df.empty:

            st.download_button(

                "Download review history",

                csv_bytes(history_df),

                "review_history.csv",

                "text/csv"

            )

        st.divider()

        st.subheader("Complete audit package")

        export_settings = {

            "dataset":
                st.session_state.dataset_name,

            "cleaning_strategy":
                strategy,

            "detection_method":
                method,

            "detection_settings":
                st.session_state.detection_settings,

            "input_rows":
                len(df),

            "output_rows":
                len(cleaned),

            "removed_rows":
                len(df) - len(cleaned),

            "labels_changed":
                changed_labels

        }

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(

            zip_buffer,

            "w",

            zipfile.ZIP_DEFLATED

        ) as archive:

            archive.writestr(

                "input_dataset.csv",

                csv_bytes(df)

            )

            archive.writestr(

                "cleaned_dataset.csv",

                csv_bytes(cleaned)

            )

            archive.writestr(

                "audit_report.csv",

                csv_bytes(audit)

            )

            archive.writestr(

                "suspicious_articles.csv",

                csv_bytes(suspicious)

            )

            archive.writestr(

                "review_history.csv",

                csv_bytes(history_df)

            )

            archive.writestr(

                "settings.json",

                json.dumps(
                    export_settings,
                    indent=4
                )

            )

        st.download_button(

            "Download complete ZIP",

            zip_buffer.getvalue(),

            "LabelLens_Audit.zip",

            "application/zip",

            type="primary",

            width="stretch"

        )

    else:

        st.info(
            "Run Noise Detection to enable automatic cleaning."
        )

    st.divider()

    st.subheader("Original Colab experiment reports")

    if not model_results.empty:

        st.download_button(

            "Download model performance report",

            csv_bytes(model_results),

            "model_results.csv",

            "text/csv"

        )

    if not detection_results.empty:

        st.download_button(

            "Download detector performance report",

            csv_bytes(detection_results),

            "detection_results.csv",

            "text/csv"

        )


# ============================================================
# FOOTER
# ============================================================

st.html("""
<div class="footer">
    LabelLens • Automated Label Noise Detection and Data Cleaning
    <br>
    Built with Python, Streamlit, Scikit-learn and Cleanlab
</div>
""")

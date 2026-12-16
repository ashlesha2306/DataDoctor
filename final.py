import io
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="DataDoctor | Dataset Health Analyzer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# FUTURISTIC NAVY / NEON THEME
# --------------------------------------------------

st.markdown(
    """
    <style>
    :root {
        --bg: #030b1b;
        --panel: #07162d;
        --panel2: #091d3a;
        --border: #123c70;
        --blue: #168cff;
        --cyan: #18d9ee;
        --text: #e8f3ff;
        --muted: #9ab8dc;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 70% 0%, rgba(0, 105, 255, .13), transparent 38%),
            linear-gradient(135deg, #020817 0%, #061329 55%, #020817 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(3, 11, 27, .85);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #06152d 0%, #020918 100%);
        border-right: 1px solid #123c70;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.2rem;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1600px;
    }

    h1, h2, h3 {
        color: #f1f7ff !important;
        letter-spacing: -.025em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #c3d8f4;
    }

    .main-title {
        font-size: 2.35rem;
        font-weight: 850;
        color: #f1f7ff;
        margin-bottom: 0;
        letter-spacing: -.04em;
    }

    .main-title span {
        color: #21b8ff;
        text-shadow: 0 0 22px rgba(22, 140, 255, .45);
    }

    .subtitle {
        color: #91b5df;
        font-size: 1rem;
        margin-bottom: 1rem;
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(9, 29, 58, .98), rgba(4, 17, 37, .98));
        border: 1px solid #123c70;
        padding: 17px 18px;
        border-radius: 15px;
        box-shadow: 0 0 22px rgba(0, 102, 255, .07);
    }

    div[data-testid="stMetric"] label {
        color: #9fc7f7 !important;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #f3f8ff !important;
        font-weight: 750;
    }

    div[data-testid="stMetricDelta"] {
        font-size: .82rem;
    }

    div.stButton > button, div.stDownloadButton > button {
        border-radius: 10px;
        border: 1px solid #087dff;
        background: linear-gradient(110deg, #087dff, #05b8e8);
        color: white;
        font-weight: 700;
        transition: .2s ease;
    }

    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #4beaff;
        box-shadow: 0 0 18px rgba(24, 217, 238, .28);
        color: white;
    }

    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        border: 1px solid #123c70;
        border-radius: 12px;
        overflow: hidden;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(7, 22, 45, .7);
        border-color: #123c70 !important;
        border-radius: 14px;
    }

    [data-testid="stAlert"] {
        border-radius: 12px;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 10px;
        padding: 8px 10px;
        margin: 3px 0;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(22, 140, 255, .13);
    }

    hr {
        border-color: #12345b;
    }

    .hero-panel {
        background: radial-gradient(circle at 85% 45%, rgba(0, 147, 255, .2), transparent 32%),
                    linear-gradient(120deg, #071a36, #061127);
        border: 1px solid #14539a;
        border-radius: 18px;
        padding: 26px 28px;
        min-height: 210px;
        box-shadow: 0 0 28px rgba(0, 100, 255, .09);
    }

    .hero-kicker {
        color: #21d9ef;
        font-size: .82rem;
        text-transform: uppercase;
        letter-spacing: .14em;
        font-weight: 750;
    }

    .hero-heading {
        color: #f3f8ff;
        font-size: 2.1rem;
        font-weight: 850;
        line-height: 1.1;
        margin: 8px 0;
    }

    .hero-copy {
        color: #a9c7eb;
        font-size: 1rem;
        max-width: 650px;
    }

    .panel-title {
        color: #eaf4ff;
        font-size: 1.05rem;
        font-weight: 750;
        margin-bottom: .25rem;
    }

    .small-muted {
        color: #8eafd5;
        font-size: .88rem;
    }

    @media (max-width: 800px) {
        .hero-heading { font-size: 1.65rem; }
        .block-container { padding-left: 1rem; padding-right: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div style="font-size:1.7rem;font-weight:850;color:#f2f7ff;">'
        '<span style="color:#18d9ee;">ϟ</span> Data<span style="color:#168cff;">Doctor</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("DATA INTELLIGENCE • ML ADVISOR")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Data Explorer",
            "Data Quality",
            "Anomaly Detection",
            "Smart Cleaning",
            "ML Readiness",
            "AI Assistant",
            "Dataset Insights",
            "ML Model Lab",
            "Reports",
        ],
        format_func=lambda item: {
            "Overview": "⌂  Overview",
            "Data Explorer": "▤  Data Profile",
            "Data Quality": "◇  Quality Diagnostics",
            "Anomaly Detection": "⌁  Anomaly Detection",
            "Smart Cleaning": "✦  Cleaning Workspace",
            "ML Readiness": "◎  ML Readiness Advisor",
            "AI Assistant": "✧  AI Data Assistant",
            "Dataset Insights": "✦  Intelligent Insights",
            "ML Model Lab": "🧠  ML Model Lab",
            "Reports": "▧  Reports & Export",
        }.get(item, item),
        label_visibility="visible",
    )

    st.divider()
    st.markdown(
        '<div style="padding:12px;border:1px solid #123c70;border-radius:12px;'
        'background:linear-gradient(145deg,#081a35,#030b1b);">'
        '<div style="color:#18d9ee;font-weight:700;">DATA DOCTOR / v3.0</div>'
        '<div style="color:#8eafd5;font-size:.8rem;">Intelligent dataset diagnostics</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption("Built with Python • Pandas • Streamlit")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

header_left, header_right = st.columns([4, 1])
with header_left:
    st.markdown(
        '<div class="main-title">Data<span>Doctor</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Intelligent dataset diagnostics & machine-learning readiness</div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown(
        '<div style="text-align:right;padding-top:12px;color:#18d9ee;font-weight:700;">'
        '● SYSTEM ONLINE</div><div style="text-align:right;color:#8eafd5;font-size:.8rem;">'
        "DATA INTELLIGENCE</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your dataset (CSV)",
    type=["csv"],
    key="dataset_uploader",
)

if uploaded_file is None:
    st.info("Upload a CSV file to begin your analysis.")

    st.markdown("### What DataDoctor can do")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("#### 📊 Data Profiling")
        st.write("Inspect columns, data types, statistics, and distributions.")

    with col2:
        st.markdown("#### 🩺 Data Quality")
        st.write("Identify missing values, duplicate rows, and potential issues.")

    with col3:
        st.markdown("#### 🤖 Intelligent Analysis")
        st.write("Investigate unusual records and prepare data for machine learning.")

    st.stop()

# --------------------------------------------------
# LOAD DATASET SAFELY
# --------------------------------------------------

try:
    df = pd.read_csv(uploaded_file)

    if df.empty:
        st.error("The CSV file contains no data.")
        st.stop()

    if len(df.columns) == 0:
        st.error("No columns were found in this file.")
        st.stop()

except Exception as error:
    st.error("The uploaded file could not be read as a CSV.")
    st.code(str(error))
    st.stop()

# Clear old cleaning results when a different dataset is uploaded.
dataset_signature = (
    uploaded_file.name,
    len(df),
    len(df.columns),
    tuple(map(str, df.columns)),
)

if st.session_state.get("dataset_signature") != dataset_signature:
    st.session_state["dataset_signature"] = dataset_signature
    st.session_state.pop("cleaned_data", None)
    st.session_state.pop("cleaning_summary", None)

st.success(f"Loaded: {uploaded_file.name}")

# --------------------------------------------------
# DATASET METRICS
# --------------------------------------------------

row_count = len(df)
column_count = len(df.columns)
missing_count = int(df.isna().sum().sum())
duplicate_count = int(df.duplicated().sum())

total_cells = df.shape[0] * df.shape[1]
missing_percentage = missing_count / total_cells * 100 if total_cells else 0
duplicate_percentage = duplicate_count / row_count * 100 if row_count else 0

numeric_df = df.select_dtypes(include="number")
categorical_df = df.select_dtypes(exclude="number")

# --------------------------------------------------
# HEALTH SCORE
# --------------------------------------------------


def get_health_score(missing_pct, duplicate_pct, anomaly_pct):
    score = 100
    score -= min(missing_pct * 0.5, 40)
    score -= min(duplicate_pct * 0.5, 25)
    score -= min(anomaly_pct * 0.25, 20)
    return max(0, min(100, round(score)))


# --------------------------------------------------
# IQR OUTLIER DETECTION
# --------------------------------------------------


def get_iqr_outliers(data):
    results = {}

    for column in data.columns:
        values = data[column].replace([np.inf, -np.inf], np.nan).dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if iqr > 0:
            count = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
            results[column] = count

    return results


iqr_results = get_iqr_outliers(numeric_df)
outlier_count = sum(iqr_results.values())

# --------------------------------------------------
# ISOLATION FOREST
# --------------------------------------------------

anomaly_flags = pd.Series(False, index=df.index)

model_data = numeric_df.replace([np.inf, -np.inf], np.nan).copy()

model_data = model_data.dropna(axis=1, how="all")

if len(df) >= 10 and not model_data.empty:
    model_data = model_data.fillna(model_data.median())
    model_data = model_data.fillna(0)
    model_data = model_data.loc[:, model_data.nunique() > 1]

    if not model_data.empty:
        try:
            model = IsolationForest(
                n_estimators=100,
                contamination="auto",
                random_state=42,
            )

            predictions = model.fit_predict(model_data)
            anomaly_flags = pd.Series(
                predictions == -1,
                index=df.index,
            )

        except Exception:
            anomaly_flags = pd.Series(False, index=df.index)

# --------------------------------------------------
# Z-SCORE DETECTION
# --------------------------------------------------

zscore_flags = pd.Series(False, index=df.index)

for column in numeric_df.columns:
    values = numeric_df[column].replace([np.inf, -np.inf], np.nan)

    std = values.std()

    if pd.notna(std) and std > 0:
        zscores = (values - values.mean()) / std
        zscore_flags |= zscores.abs().gt(3).fillna(False)

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":
    st.markdown(
        '<div class="hero-panel">'
        '<div class="hero-kicker">Dataset intelligence platform</div>'
        '<div class="hero-heading">Know your data.<br><span style="color:#18baff;">Build better models.</span></div>'
        '<div class="hero-copy">DataDoctor diagnoses data-quality issues, highlights unusual records, '
        "and helps you evaluate machine-learning readiness before training a model.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    health_score = get_health_score(
        missing_percentage,
        duplicate_percentage,
        anomaly_flags.mean() * 100,
    )

    st.markdown("### ◈ Dataset at a glance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TOTAL ROWS", f"{row_count:,}")
    c2.metric("FEATURE COLUMNS", f"{column_count:,}")
    c3.metric(
        "MISSING CELLS", f"{missing_count:,}", f"{missing_percentage:.2f}% of cells"
    )
    c4.metric(
        "DUPLICATE ROWS", f"{duplicate_count:,}", f"{duplicate_percentage:.2f}% of rows"
    )

    st.write("")
    left, right = st.columns([1.05, 1.95], gap="large")

    with left:
        st.markdown("### ◉ Dataset Health")
        with st.container(border=True):
            st.markdown(
                f'<div style="text-align:center;padding:14px 6px 4px;">'
                f'<div style="font-size:.85rem;color:#9fc7f7;letter-spacing:.12em;">HEALTH INDICATOR</div>'
                f'<div style="font-size:3.6rem;font-weight:850;color:#18d9ee;'
                f'text-shadow:0 0 22px rgba(24,217,238,.28);">{health_score}</div>'
                f'<div style="color:#8eafd5;">out of 100</div></div>',
                unsafe_allow_html=True,
            )
            st.progress(health_score / 100)
            if health_score >= 80:
                st.success("Good starting point — review the remaining findings.")
            elif health_score >= 50:
                st.warning("Several data-quality issues need attention.")
            else:
                st.error("Prioritize data-quality improvements before modelling.")
            st.caption(
                "Project-defined heuristic, not an industry-standard certification."
            )

    with right:
        st.markdown("### ◈ Quality Signal Monitor")
        issue_df = pd.DataFrame(
            {
                "Issue": [
                    "Missing cells",
                    "Duplicate rows",
                    "IQR outliers",
                    "Anomaly flags",
                ],
                "Count": [
                    missing_count,
                    duplicate_count,
                    outlier_count,
                    int(anomaly_flags.sum()),
                ],
            }
        ).set_index("Issue")
        st.bar_chart(issue_df, color="#18baff", height=245)
        st.caption("Counts are calculated from the currently uploaded dataset.")

    st.write("")
    st.markdown("### ◈ Quick diagnostics")
    q1, q2, q3 = st.columns(3)
    with q1:
        with st.container(border=True):
            st.markdown("#### ✧ Missingness")
            if missing_count:
                st.warning(f"{missing_count:,} missing cells detected.")
                st.write(
                    "Inspect columns with missing values and choose an appropriate treatment."
                )
            else:
                st.success("No missing cells detected.")
    with q2:
        with st.container(border=True):
            st.markdown("#### ⌁ Repeated records")
            if duplicate_count:
                st.warning(f"{duplicate_count:,} duplicate rows detected.")
                st.write(
                    "Review whether repeated records are accidental before removing them."
                )
            else:
                st.success("No duplicate rows detected.")
    with q3:
        with st.container(border=True):
            st.markdown("#### ◎ ML preparation")
            st.write(
                "Evaluate target suitability, class balance, and feature selection."
            )
            st.info(
                "Choose **ML Readiness Advisor** in the sidebar for a task-specific assessment."
            )

    st.markdown("### ◈ Dataset preview")
    st.dataframe(df.head(8), use_container_width=True)
    st.caption(
        f"Current file: {uploaded_file.name}  •  {row_count:,} rows  •  {column_count:,} columns"
    )

# --------------------------------------------------
# DATA EXPLORER
# --------------------------------------------------

elif page == "Data Explorer":
    st.header("Data Explorer")
    st.write("Explore the structure and statistical properties of your data.")

    st.subheader("Column Information")

    info = pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Missing (%)": (df.isna().mean().values * 100).round(2),
            "Unique Values": df.nunique(dropna=True).values,
        }
    )

    st.dataframe(info, hide_index=True, use_container_width=True)

    st.subheader("Descriptive Statistics")
    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True,
    )

    if not numeric_df.empty:
        st.subheader("Numerical Distribution")

        selected_column = st.selectbox(
            "Choose a numerical column",
            numeric_df.columns.tolist(),
        )

        values = numeric_df[selected_column].replace([np.inf, -np.inf], np.nan).dropna()

        if not values.empty:
            fig, ax = plt.subplots()
            values.hist(bins=20, ax=ax)
            ax.set_title(f"Distribution of {selected_column}")
            ax.set_xlabel(str(selected_column))
            ax.set_ylabel("Frequency")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("No valid numerical values are available to plot.")

    if len(numeric_df.columns) >= 2:
        st.subheader("Correlation Analysis")

        corr = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(8, 5))
        image = ax.imshow(corr, aspect="auto", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.columns)
        fig.colorbar(image, ax=ax, label="Correlation")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

# --------------------------------------------------
# DATA QUALITY
# --------------------------------------------------

elif page == "Data Quality":
    st.header("Data Quality Analysis")

    c1, c2, c3 = st.columns(3)
    c1.metric("Missing Cells", missing_count)
    c2.metric("Duplicate Rows", duplicate_count)
    c3.metric("Potential IQR Outliers", outlier_count)

    st.subheader("Missing Values by Column")
    missing_by_column = df.isna().sum()
    missing_by_column = missing_by_column[missing_by_column > 0]

    if not missing_by_column.empty:
        st.bar_chart(missing_by_column)
    else:
        st.success("No missing values detected.")

    st.subheader("Duplicate Records")

    if duplicate_count:
        st.dataframe(
            df.loc[df.duplicated(keep=False)],
            use_container_width=True,
        )
    else:
        st.success("No duplicate rows detected.")

    st.subheader("Potential Numerical Outliers")

    if iqr_results:
        st.dataframe(
            pd.DataFrame(
                {
                    "Column": list(iqr_results.keys()),
                    "Potential Outliers": list(iqr_results.values()),
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("No numerical columns with enough variation were found.")

    st.caption(
        "Outlier detection highlights unusual values; it does not prove "
        "that those values are incorrect."
    )

# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

elif page == "Anomaly Detection":
    st.header("Anomaly Detection")
    st.write("Compare different methods for identifying unusual numeric records.")

    method = st.selectbox(
        "Choose a detection method",
        [
            "Isolation Forest",
            "IQR",
            "Z-score",
        ],
    )

    if method == "Isolation Forest":
        flags = anomaly_flags
        description = "Isolation Forest uses patterns across numeric columns."
    elif method == "Z-score":
        flags = zscore_flags
        description = (
            "Z-score flags values more than three standard deviations from the mean."
        )
    else:
        flags = pd.Series(False, index=df.index)

        for column in numeric_df.columns:
            values = numeric_df[column].replace([np.inf, -np.inf], np.nan)
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1

            if pd.notna(iqr) and iqr > 0:
                flags |= ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).fillna(
                    False
                )

        description = "IQR flags values outside the usual interquartile range."

    st.info(description)

    flagged_count = int(flags.sum())
    st.metric("Potentially Unusual Records", flagged_count)

    if flagged_count:
        flagged_data = df.loc[flags].copy()
        flagged_data.insert(0, "Original Row", flagged_data.index)
        flagged_data["Detection Result"] = "Review recommended"

        st.dataframe(flagged_data, use_container_width=True)

        st.download_button(
            "Download Flagged Records",
            data=flagged_data.to_csv(index=False).encode("utf-8"),
            file_name="datadoctor_flagged_records.csv",
            mime="text/csv",
        )
    else:
        st.info("This method did not flag any records.")

    st.caption("Flags indicate records for review, not confirmed errors.")

# --------------------------------------------------
# SMART CLEANING
# --------------------------------------------------


elif page == "Smart Cleaning":
    st.header("🧹 Smart Cleaning Center")

    st.write(
        "Diagnose data-quality issues, choose cleaning operations, "
        "preview their impact, and download the cleaned dataset."
    )

    original = df.copy()

    # ------------------------------------------
    # 1. DATASET QUALITY METRICS
    # ------------------------------------------

    def get_quality_metrics(data):
        total_cells = data.shape[0] * data.shape[1]

        missing_cells = int(data.isna().sum().sum())
        duplicate_rows = int(data.duplicated().sum())

        missing_percentage = missing_cells / total_cells * 100 if total_cells > 0 else 0

        duplicate_percentage = duplicate_rows / len(data) * 100 if len(data) > 0 else 0

        score = max(
            0,
            min(
                100,
                100 - (missing_percentage * 0.5) - (duplicate_percentage * 0.5),
            ),
        )

        return {
            "Rows": len(data),
            "Columns": len(data.columns),
            "Missing Cells": missing_cells,
            "Duplicate Rows": duplicate_rows,
            "Missing Percentage": round(missing_percentage, 2),
            "Duplicate Percentage": round(duplicate_percentage, 2),
            "Quality Score": round(score, 1),
        }

    original_metrics = get_quality_metrics(original)

    # ------------------------------------------
    # 2. DATASET DIAGNOSTICS
    # ------------------------------------------

    st.subheader("🔍 Dataset Diagnostics")

    diagnostic_col1, diagnostic_col2, diagnostic_col3 = st.columns(3)

    diagnostic_col1.metric("Total Rows", f"{len(original):,}")

    diagnostic_col2.metric("Missing Cells", f"{original_metrics['Missing Cells']:,}")

    diagnostic_col3.metric("Duplicate Rows", f"{original_metrics['Duplicate Rows']:,}")

    missing_by_column = original.isna().sum()
    columns_with_missing = missing_by_column[missing_by_column > 0]

    if not columns_with_missing.empty:
        st.warning(f"{len(columns_with_missing)} column(s) contain missing values.")

        missing_details = pd.DataFrame(
            {
                "Column": columns_with_missing.index,
                "Missing Values": columns_with_missing.values,
                "Missing Percentage": [
                    round(value / len(original) * 100, 2) if len(original) > 0 else 0
                    for value in columns_with_missing.values
                ],
            }
        )

        st.dataframe(
            missing_details,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("No missing values detected.")

    if original_metrics["Duplicate Rows"] > 0:
        st.warning(f"{original_metrics['Duplicate Rows']} duplicate row(s) detected.")
    else:
        st.success("No duplicate rows detected.")

    # ------------------------------------------
    # 3. CLEANING OPTIONS
    # ------------------------------------------

    st.divider()
    st.subheader("⚙️ Choose Cleaning Operations")

    method = st.selectbox(
        "How should missing values be handled?",
        [
            "Leave missing values unchanged",
            "Remove rows with missing values",
            "Fill numerical values with median",
            "Fill numerical values with mean",
            "Fill all columns with mode",
        ],
        key="smart_cleaning_method",
    )

    remove_duplicates = st.checkbox(
        "Remove duplicate rows",
        value=True,
        key="smart_remove_duplicates",
    )

    st.caption(
        "Numerical mean and median methods only fill numerical columns. "
        "Missing values in other columns remain unchanged."
    )

    # ------------------------------------------
    # 4. GENERATE CLEANED DATASET
    # ------------------------------------------

    if st.button(
        "🧪 Preview Cleaning",
        type="primary",
        key="preview_smart_cleaning",
    ):
        cleaned = original.copy()

        rows_before = len(cleaned)

        # Track rows removed due to missing values
        if method == "Remove rows with missing values":
            cleaned = cleaned.dropna()

        # Fill numerical values with median
        elif method == "Fill numerical values with median":
            numerical_columns = cleaned.select_dtypes(include="number").columns

            for column in numerical_columns:
                median_value = cleaned[column].median()

                if pd.notna(median_value):
                    cleaned[column] = cleaned[column].fillna(median_value)

        # Fill numerical values with mean
        elif method == "Fill numerical values with mean":
            numerical_columns = cleaned.select_dtypes(include="number").columns

            for column in numerical_columns:
                mean_value = cleaned[column].mean()

                if pd.notna(mean_value):
                    cleaned[column] = cleaned[column].fillna(mean_value)

        # Fill missing values with mode
        elif method == "Fill all columns with mode":
            for column in cleaned.columns:
                modes = cleaned[column].mode(dropna=True)

                if not modes.empty:
                    cleaned[column] = cleaned[column].fillna(modes.iloc[0])

        rows_after_missing = len(cleaned)

        rows_removed_missing = rows_before - rows_after_missing

        # Remove duplicate rows after handling missing values
        rows_removed_duplicates = 0

        if remove_duplicates:
            rows_before_duplicates = len(cleaned)

            cleaned = cleaned.drop_duplicates()

            rows_removed_duplicates = rows_before_duplicates - len(cleaned)

        # Store results and a copy of the original dataset
        st.session_state["cleaned_data"] = cleaned.copy()
        st.session_state["cleaning_original"] = original.copy()

        st.session_state["cleaning_summary"] = {
            "method": method,
            "remove_duplicates": remove_duplicates,
            "rows_removed_missing": rows_removed_missing,
            "rows_removed_duplicates": rows_removed_duplicates,
            "missing_cells_resolved": max(
                0,
                int(original.isna().sum().sum()) - int(cleaned.isna().sum().sum()),
            ),
        }

        st.session_state["cleaning_dataset_columns"] = list(original.columns)

        st.session_state["cleaning_dataset_shape"] = original.shape

        st.success("Cleaning preview generated successfully!")

    # ------------------------------------------
    # 5. DISPLAY RESULTS
    # ------------------------------------------

    if "cleaned_data" in st.session_state:
        cleaned = st.session_state["cleaned_data"]

        previous_original = st.session_state.get("cleaning_original")

        # Check whether the current dataset matches the one
        # used to generate the cleaning preview.
        same_dataset = previous_original is not None and original.equals(
            previous_original
        )

        if not same_dataset:
            st.warning(
                "The uploaded dataset has changed since the last preview. "
                "Click 'Preview Cleaning' to generate updated results."
            )

        else:
            cleaned_metrics = get_quality_metrics(cleaned)

            st.divider()
            st.subheader("📊 Before vs. After Cleaning")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Rows",
                cleaned_metrics["Rows"],
                delta=(cleaned_metrics["Rows"] - original_metrics["Rows"]),
            )

            col2.metric(
                "Missing Cells",
                cleaned_metrics["Missing Cells"],
                delta=(
                    original_metrics["Missing Cells"] - cleaned_metrics["Missing Cells"]
                ),
                delta_color="normal",
            )

            col3.metric(
                "Duplicate Rows",
                cleaned_metrics["Duplicate Rows"],
                delta=(
                    original_metrics["Duplicate Rows"]
                    - cleaned_metrics["Duplicate Rows"]
                ),
                delta_color="normal",
            )

            score_col1, score_col2 = st.columns(2)

            score_col1.metric(
                "Original Quality Score",
                f"{original_metrics['Quality Score']}/100",
            )

            score_col2.metric(
                "Cleaned Quality Score",
                f"{cleaned_metrics['Quality Score']}/100",
                delta=round(
                    cleaned_metrics["Quality Score"]
                    - original_metrics["Quality Score"],
                    1,
                ),
            )

            st.caption(
                "The quality score is a heuristic based on missing-cell "
                "percentage and duplicate-row percentage. It is not a "
                "universal measure of dataset quality."
            )

            # ------------------------------------------
            # 6. QUALITY COMPARISON CHART
            # ------------------------------------------

            st.subheader("📈 Quality Comparison")

            comparison_df = pd.DataFrame(
                {
                    "Before Cleaning": [
                        original_metrics["Missing Cells"],
                        original_metrics["Duplicate Rows"],
                    ],
                    "After Cleaning": [
                        cleaned_metrics["Missing Cells"],
                        cleaned_metrics["Duplicate Rows"],
                    ],
                },
                index=[
                    "Missing Cells",
                    "Duplicate Rows",
                ],
            )

            st.bar_chart(comparison_df)

            # ------------------------------------------
            # 7. CLEANING SUMMARY
            # ------------------------------------------

            st.subheader("📝 Cleaning Summary")

            summary = st.session_state.get(
                "cleaning_summary",
                {},
            )

            summary_col1, summary_col2 = st.columns(2)

            summary_col1.metric(
                "Rows Removed (Missing Values)",
                summary.get("rows_removed_missing", 0),
            )

            summary_col2.metric(
                "Rows Removed (Duplicates)",
                summary.get("rows_removed_duplicates", 0),
            )

            st.write(
                "**Missing-value method:**",
                summary.get("method", "Not specified"),
            )

            st.write(
                "**Duplicate removal:**",
                "Enabled" if summary.get("remove_duplicates", False) else "Disabled",
            )

            st.write(
                "**Missing cells resolved:**",
                summary.get("missing_cells_resolved", 0),
            )

            # ------------------------------------------
            # 8. CLEANED DATASET PREVIEW
            # ------------------------------------------

            st.subheader("👀 Cleaned Dataset Preview")

            st.dataframe(
                cleaned.head(100),
                use_container_width=True,
            )

            st.caption("Showing up to the first 100 rows of the cleaned dataset.")

            # ------------------------------------------
            # 9. DOWNLOAD CLEANED DATASET
            # ------------------------------------------

            st.download_button(
                "📥 Download Cleaned CSV",
                data=cleaned.to_csv(index=False).encode("utf-8"),
                file_name="datadoctor_cleaned.csv",
                mime="text/csv",
                key="download_cleaned_csv",
            )

            # ------------------------------------------
            # 10. DOWNLOAD CLEANING REPORT
            # ------------------------------------------

            report_metrics = [
                "Rows",
                "Columns",
                "Missing Cells",
                "Duplicate Rows",
                "Missing Percentage",
                "Duplicate Percentage",
                "Quality Score",
            ]

            report_df = pd.DataFrame(
                [
                    {
                        "Metric": metric,
                        "Before Cleaning": original_metrics[metric],
                        "After Cleaning": cleaned_metrics[metric],
                    }
                    for metric in report_metrics
                ]
            )

            st.download_button(
                "📄 Download Cleaning Report",
                data=report_df.to_csv(index=False).encode("utf-8"),
                file_name="datadoctor_cleaning_report.csv",
                mime="text/csv",
                key="download_cleaning_report",
            )

# --------------------------------------------------
# ML READINESS
# --------------------------------------------------


elif page == "ML Readiness":
    st.header("🧠 ML Readiness Advisor")

    st.write(
        "Evaluate your dataset before machine-learning model development. "
        "Identify data-quality issues, inspect your target variable, "
        "and receive recommendations."
    )

    st.info(
        "This advisor performs preliminary checks. "
        "It does not guarantee model accuracy or suitability."
    )

    # ------------------------------------------
    # 1. SELECT MACHINE-LEARNING TASK
    # ------------------------------------------

    st.subheader("1. Define Your ML Task")

    ml_task = st.selectbox(
        "What type of problem are you solving?",
        [
            "Classification",
            "Regression",
        ],
        help=(
            "Classification predicts categories, while regression "
            "predicts numerical values."
        ),
    )

    # ------------------------------------------
    # 2. SELECT TARGET COLUMN
    # ------------------------------------------

    st.subheader("2. Select Target and Features")

    target_column = st.selectbox(
        "Select the target column you want to predict",
        ["None"] + df.columns.tolist(),
    )

    available_features = [column for column in df.columns if column != target_column]

    selected_features = st.multiselect(
        "Select input features for your model",
        available_features,
        default=available_features,
    )
    # Feature Validation
    st.subheader("🔎 Feature Validation")

    if not selected_features:
        st.warning(
            "No input features selected. "
            "Select at least one feature for ML readiness assessment."
        )
    else:
        constant_features = [
            col for col in selected_features if df[col].nunique(dropna=True) <= 1
        ]

        high_missing_features = [
            col for col in selected_features if df[col].isnull().mean() > 0.40
        ]

        if constant_features:
            st.warning(
                "Constant or empty features detected: "
                + ", ".join(constant_features)
                + ". Consider removing them."
            )
        else:
            st.success("No constant or completely empty features detected.")

        if high_missing_features:
            st.warning(
                "Features with more than 40% missing values: "
                + ", ".join(high_missing_features)
                + ". Review them before model training."
            )
        else:
            st.success("No selected features have more than 40% missing values.")

    # ------------------------------------------
    # 3. DATASET HEALTH CHECKS
    # ------------------------------------------

    st.subheader("3. Dataset Health Assessment")

    total_rows = len(df)
    total_columns = len(df.columns)
    total_cells = total_rows * total_columns

    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    missing_percentage = (missing_count / total_cells) * 100 if total_cells > 0 else 0

    numeric_df = df.select_dtypes(include="number")
    categorical_df = df.select_dtypes(include=["object", "category", "string", "bool"])

    # Count potential numerical outliers using IQR
    outlier_count = 0

    for column in numeric_df.columns:
        series = numeric_df[column].dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        if iqr > 0:
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            outlier_count += int(
                ((series < lower_bound) | (series > upper_bound)).sum()
            )

    checks = [
        {
            "Check": "Missing values",
            "Result": "Needs attention" if missing_count else "Passed",
            "Details": (f"{missing_count} missing cells ({missing_percentage:.2f}%)"),
        },
        {
            "Check": "Duplicate rows",
            "Result": "Needs attention" if duplicate_count else "Passed",
            "Details": f"{duplicate_count} duplicate rows",
        },
        {
            "Check": "Numerical features",
            "Result": "Available" if len(numeric_df.columns) else "Not found",
            "Details": f"{len(numeric_df.columns)} numerical columns",
        },
        {
            "Check": "Categorical features",
            "Result": ("Available" if len(categorical_df.columns) else "Not found"),
            "Details": (f"{len(categorical_df.columns)} categorical columns"),
        },
        {
            "Check": "Potential outliers",
            "Result": "Needs review" if outlier_count else "No IQR outliers found",
            "Details": f"{outlier_count} potential outlier values",
        },
    ]

    st.dataframe(
        pd.DataFrame(checks),
        hide_index=True,
        use_container_width=True,
    )

    # ------------------------------------------
    # 4. TARGET COLUMN ANALYSIS
    # ------------------------------------------

    st.subheader("4. Target Variable Analysis")

    recommendations = []
    high_issues = 0
    medium_issues = 0

    if missing_count > 0:
        recommendations.append(
            "Handle missing values using a suitable imputation or row-removal strategy."
        )
        medium_issues += 1

    if duplicate_count > 0:
        recommendations.append(
            "Review duplicate rows and remove them if they are "
            "unintended repeated records."
        )
        medium_issues += 1

    if outlier_count > 0:
        recommendations.append(
            "Inspect potential numerical outliers before deciding "
            "whether to retain, transform, or remove them."
        )
        medium_issues += 1

    if target_column == "None":
        recommendations.append(
            "Select a target column to assess the dataset for "
            "a specific prediction task."
        )
        medium_issues += 1

    else:
        target = df[target_column]
        target_missing = int(target.isna().sum())
        target_unique = int(target.nunique(dropna=True))

        st.write(f"**Target column:** {target_column}")
        st.write(f"**Missing target values:** {target_missing}")
        st.write(f"**Unique target values:** {target_unique}")

        if target_missing > 0:
            recommendations.append(
                "Handle missing values in the target column. "
                "Rows without known target values often cannot "
                "be used for supervised training."
            )
            high_issues += 1

        if target_unique <= 1:
            recommendations.append(
                "The target has one or fewer distinct non-missing "
                "values. Check whether it can support your chosen task."
            )
            high_issues += 1

        if ml_task == "Classification":
            if target_unique > 1:
                class_counts = target.value_counts(dropna=True)

                st.write("**Target class distribution:**")
                st.bar_chart(class_counts)

                largest_class = int(class_counts.max())
                smallest_class = int(class_counts.min())

                if smallest_class > 0:
                    imbalance_ratio = largest_class / smallest_class

                    if imbalance_ratio >= 3:
                        st.warning(
                            "Possible class imbalance detected. "
                            f"The largest class is {imbalance_ratio:.1f} "
                            "times the size of the smallest class."
                        )

                        recommendations.append(
                            "Review class imbalance. Consider "
                            "stratified splitting, suitable evaluation "
                            "metrics, or resampling when appropriate."
                        )
                        medium_issues += 1
                    else:
                        st.success(
                            "No strong class imbalance detected "
                            "using the simple 3:1 screening threshold."
                        )

                if target_unique > 50:
                    st.warning(
                        "This target has many unique values. "
                        "Confirm that classification is appropriate "
                        "and that the target represents categories."
                    )
                    medium_issues += 1

        elif ml_task == "Regression":
            if not pd.api.types.is_numeric_dtype(target):
                st.warning(
                    "The selected target is non-numerical. "
                    "Regression usually requires a numerical target. "
                    "Check the column or choose Classification."
                )

                recommendations.append(
                    "For regression, verify that the target is "
                    "numerical and represents the quantity to predict."
                )
                medium_issues += 1
            else:
                st.success("The selected target has a numerical data type.")

    # ------------------------------------------
    # 5. FEATURE AND LEAKAGE CHECK
    # ------------------------------------------

    st.subheader("5. Feature Selection and Leakage Check")

    if target_column != "None" and target_column in selected_features:
        st.error(
            "Target leakage warning: the target column must not "
            "be used as an input feature."
        )
        high_issues += 1

    elif target_column != "None":
        st.success("The selected target is excluded from your input features.")

    if not selected_features:
        st.warning("Select at least one input feature.")
        recommendations.append(
            "Select appropriate input features before model development."
        )
        medium_issues += 1
    else:
        st.write("**Selected features:**", ", ".join(selected_features))

    st.caption(
        "This check detects whether the target is included as an input. "
        "Other forms of data leakage require additional investigation."
    )

    # ------------------------------------------
    # 6. READINESS SCORE
    # ------------------------------------------

    st.subheader("6. Preliminary ML Readiness")

    issue_count = high_issues + medium_issues

    # Start at 100 and reduce points for identified issues.
    readiness_score = max(
        0,
        100 - (high_issues * 20) - (medium_issues * 10),
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Readiness Score", f"{readiness_score}/100")
    col2.metric("High-Priority Issues", high_issues)
    col3.metric("Other Issues", medium_issues)

    st.progress(readiness_score / 100)

    if target_column == "None":
        st.warning(
            "Assessment is incomplete. Select a target column "
            "for a more task-specific evaluation."
        )
    elif readiness_score >= 80:
        st.success(
            "Initial assessment: relatively ready for further "
            "machine-learning preparation."
        )
    elif readiness_score >= 50:
        st.warning(
            "Initial assessment: some issues should be reviewed "
            "before model development."
        )
    else:
        st.error(
            "Initial assessment: address important issues before "
            "proceeding with model development."
        )

    st.caption(
        "The readiness score is a simple heuristic based on detected "
        "issues, not a scientifically validated measure of model quality."
    )

    # ------------------------------------------
    # 7. RECOMMENDATIONS
    # ------------------------------------------

    st.subheader("7. Recommended Next Steps")

    if recommendations:
        for number, recommendation in enumerate(recommendations, start=1):
            st.write(f"**{number}.** {recommendation}")
    else:
        st.success(
            "No issues were detected by these preliminary checks. "
            "Continue with appropriate preprocessing and model validation."
        )

    # ------------------------------------------
    # 8. DOWNLOAD REPORT
    # ------------------------------------------

    st.subheader("8. Download Assessment Report")

    report_lines = [
        "DATADOCTOR - ML READINESS ASSESSMENT",
        "=" * 42,
        f"Dataset rows: {total_rows}",
        f"Dataset columns: {total_columns}",
        f"ML task: {ml_task}",
        f"Target column: {target_column}",
        f"Selected features: {', '.join(selected_features) if selected_features else 'None'}",
        f"Missing cells: {missing_count} ({missing_percentage:.2f}%)",
        f"Duplicate rows: {duplicate_count}",
        f"Potential numerical outliers: {outlier_count}",
        f"Readiness score: {readiness_score}/100",
        f"High-priority issues: {high_issues}",
        f"Other issues: {medium_issues}",
        "",
        "RECOMMENDATIONS",
        "-" * 20,
    ]

    if recommendations:
        report_lines.extend(
            f"{number}. {recommendation}"
            for number, recommendation in enumerate(recommendations, start=1)
        )
    else:
        report_lines.append("No issues detected by the preliminary checks.")

    report_lines.extend(
        [
            "",
            "Note: This is a preliminary heuristic assessment. "
            "It does not guarantee model accuracy or dataset suitability.",
        ]
    )

    st.download_button(
        "Download ML Readiness Report",
        data="\n".join(report_lines),
        file_name="datadoctor_ml_readiness_report.txt",
        mime="text/plain",
    )
elif page == "AI Assistant":
    st.header("✧ DataDoctor AI Data Assistant")
    st.write(
        "Investigate your dataset, review detected quality issues, "
        "and get practical recommendations."
    )

    missing_counts = df.isna().sum()
    missing_columns = missing_counts[missing_counts > 0]
    numeric_data = df.select_dtypes(include="number")

    st.markdown("### ◈ Dataset snapshot")
    a1, a2, a3 = st.columns(3)
    a1.metric("Rows", f"{len(df):,}")
    a2.metric("Columns", f"{len(df.columns):,}")
    a3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")

    # ------------------------------------------
    # 2. AUTOMATIC ISSUE DETECTION
    # ------------------------------------------

    recommendations = []

    # Missing values
    for column, count in missing_columns.items():
        percentage = count / len(df) * 100 if len(df) > 0 else 0

        if percentage >= 50:
            severity = "HIGH"
            action = (
                "Review this column carefully. If the missing "
                "values cannot be recovered, consider whether "
                "the column should be retained."
            )

        elif pd.api.types.is_numeric_dtype(df[column]):
            severity = "MEDIUM"
            action = (
                "Consider filling missing values with the median. "
                "Check the data distribution before choosing a method."
            )

        else:
            severity = "MEDIUM"
            action = (
                "Consider filling missing values with the mode "
                "or using an appropriate category such as Unknown."
            )

        recommendations.append(
            {
                "Issue": f"Missing values in '{column}'",
                "Severity": severity,
                "Details": f"{count} missing values ({percentage:.1f}%).",
                "Recommendation": action,
            }
        )

    # Duplicate records
    if duplicate_count > 0:
        recommendations.append(
            {
                "Issue": "Duplicate Records",
                "Severity": "MEDIUM",
                "Details": f"{duplicate_count} duplicate rows detected.",
                "Recommendation": (
                    "Review the duplicate rows and remove them if "
                    "they represent unintended repeated records."
                ),
            }
        )

    # Numerical outliers using IQR
    outlier_columns = {}

    for column in numeric_data.columns:
        values = numeric_data[column].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        count = int(((values < lower_limit) | (values > upper_limit)).sum())

        if count > 0:
            outlier_columns[column] = count

            recommendations.append(
                {
                    "Issue": f"Potential Outliers in '{column}'",
                    "Severity": "MEDIUM",
                    "Details": f"{count} unusual numerical values detected.",
                    "Recommendation": (
                        "Inspect these values before modifying them. "
                        "Outliers may be valid observations."
                    ),
                }
            )

    # Constant columns
    for column in df.columns:
        if df[column].nunique(dropna=False) <= 1:
            recommendations.append(
                {
                    "Issue": f"Constant Column: '{column}'",
                    "Severity": "LOW",
                    "Details": ("This column contains only one distinct value."),
                    "Recommendation": (
                        "Check whether this column provides useful "
                        "information. Consider removing it if unnecessary."
                    ),
                }
            )

    # ------------------------------------------
    # 3. RECOMMENDATION SUMMARY
    # ------------------------------------------

    st.subheader("🔍 Data Quality Recommendations")

    high_count = sum(item["Severity"] == "HIGH" for item in recommendations)

    medium_count = sum(item["Severity"] == "MEDIUM" for item in recommendations)

    low_count = sum(item["Severity"] == "LOW" for item in recommendations)

    col1, col2, col3 = st.columns(3)

    col1.metric("High Severity", high_count)
    col2.metric("Medium Severity", medium_count)
    col3.metric("Low Severity", low_count)

    if not recommendations:
        st.success("No common data quality issues were detected.")

        st.info(
            "This does not guarantee that the dataset is error-free. "
            "The checks cover missing values, duplicates, potential "
            "numerical outliers, and constant columns."
        )

    else:
        for number, item in enumerate(recommendations, start=1):
            with st.container(border=True):
                st.markdown(f"### {number}. {item['Issue']}")

                severity = item["Severity"]

                if severity == "HIGH":
                    st.error(f"Severity: {severity}")

                elif severity == "MEDIUM":
                    st.warning(f"Severity: {severity}")

                else:
                    st.info(f"Severity: {severity}")

                st.write(f"**Finding:** {item['Details']}")

                st.write(f"**Recommended Action:** {item['Recommendation']}")

    st.divider()

    # ------------------------------------------
    # 4. INTERACTIVE DATASET ASSISTANT
    # ------------------------------------------

    st.subheader("💬 Ask About Your Dataset")

    question = st.selectbox(
        "Choose a question",
        [
            "How many rows and columns are there?",
            "Which columns have missing values?",
            "How many duplicate rows are present?",
            "Show numerical summary statistics.",
            "Which column has the most missing values?",
            "What are the column data types?",
            "Which numerical columns have potential outliers?",
            "What should I fix first?",
        ],
    )

    if st.button("Get Answer", key="assistant_answer"):
        if question == "How many rows and columns are there?":
            st.write(f"Your dataset has {len(df)} rows and {len(df.columns)} columns.")

        elif question == "Which columns have missing values?":
            if missing_columns.empty:
                st.success("No missing values were detected.")

            else:
                st.dataframe(
                    missing_columns.rename("Missing Values")
                    .reset_index()
                    .rename(columns={"index": "Column"}),
                    hide_index=True,
                    use_container_width=True,
                )

        elif question == "How many duplicate rows are present?":
            st.write(f"There are {duplicate_count} duplicate rows.")

        elif question == "Show numerical summary statistics.":
            if numeric_data.empty:
                st.info("No numerical columns were found.")

            else:
                st.dataframe(
                    numeric_data.describe().transpose(),
                    use_container_width=True,
                )

        elif question == "Which column has the most missing values?":
            if missing_counts.max() == 0:
                st.success("No missing values were detected.")

            else:
                column = missing_counts.idxmax()

                st.write(
                    f"'{column}' has the most missing values: "
                    f"{int(missing_counts.max())}."
                )

        elif question == "What are the column data types?":
            st.dataframe(
                pd.DataFrame(
                    {
                        "Column": df.columns.astype(str),
                        "Data Type": df.dtypes.astype(str).values,
                    }
                ),
                hide_index=True,
                use_container_width=True,
            )

        elif question == "Which numerical columns have potential outliers?":
            if not outlier_columns:
                st.success(
                    "No potential numerical outliers were detected by the IQR method."
                )

            else:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Column": column,
                                "Potential Outliers": count,
                            }
                            for column, count in outlier_columns.items()
                        ]
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

        elif question == "What should I fix first?":
            if high_count > 0:
                st.warning(
                    "Start by reviewing high-severity issues, "
                    "especially columns with substantial missing data."
                )

            elif recommendations:
                st.info(
                    "Review missing values and duplicate records first. "
                    "Then inspect potential outliers and constant columns."
                )

            else:
                st.success(
                    "No common issues were detected. Review the dataset's "
                    "meaning, data types, and suitability for your intended "
                    "analysis."
                )


# --------------------------------------------------
# INTELLIGENT DATASET INSIGHTS
# --------------------------------------------------

elif page == "Dataset Insights":
    st.header("✦ Intelligent Dataset Insights")
    st.write(
        "A data-driven interpretation of your uploaded dataset. "
        "These findings are generated from statistical checks, without an external AI API."
    )

    rows = len(df)
    cols = len(df.columns)
    total_cells = rows * cols
    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())
    missing_pct = (missing_total / total_cells * 100) if total_cells else 0
    duplicate_pct = (duplicate_total / rows * 100) if rows else 0

    # Dataset snapshot
    st.subheader("1. Dataset Snapshot")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{rows:,}")
    m2.metric("Columns", f"{cols:,}")
    m3.metric("Missing Cells", f"{missing_total:,}", f"{missing_pct:.2f}%")
    m4.metric("Duplicate Rows", f"{duplicate_total:,}", f"{duplicate_pct:.2f}%")

    # Profile each column
    st.subheader("2. Column-Level Findings")
    profile = pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Data Type": df.dtypes.astype(str).values,
            "Missing Count": df.isna().sum().values,
            "Missing (%)": (df.isna().mean().values * 100).round(2),
            "Unique Values": df.nunique(dropna=True).values,
        }
    )
    profile["Unique (%)"] = (df.nunique(dropna=True).values / max(rows, 1) * 100).round(
        2
    )
    st.dataframe(profile, hide_index=True, use_container_width=True)

    # Generate interpretations based on actual values
    insights = []
    actions = []
    if missing_total:
        worst_col = df.isna().mean().idxmax()
        worst_pct = float(df[worst_col].isna().mean() * 100)
        insights.append(
            f"Missing data: {missing_total:,} cells ({missing_pct:.2f}% of all cells) are empty. '{worst_col}' has the highest missingness ({worst_pct:.2f}%)."
        )
        actions.append(
            f"Review missing values in '{worst_col}' first. Choose an imputation or removal strategy based on what the column means."
        )
    else:
        insights.append("Missing data: no missing cells were detected.")

    if duplicate_total:
        insights.append(
            f"Repeated records: {duplicate_total:,} duplicate rows were detected ({duplicate_pct:.2f}% of rows)."
        )
        actions.append(
            "Check whether duplicate rows represent accidental repeats before removing them."
        )
    else:
        insights.append("Repeated records: no duplicate rows were detected.")

    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=False) <= 1]
    if constant_cols:
        insights.append(
            "Constant columns: "
            + ", ".join(constant_cols)
            + ". These columns have little or no variation."
        )
        actions.append(
            "Check constant columns and consider removing them if they do not carry useful meaning."
        )
    else:
        insights.append("Constant columns: none detected.")

    high_missing_cols = [str(c) for c in df.columns if df[c].isna().mean() > 0.40]
    if high_missing_cols:
        insights.append(
            "High missingness: more than 40% of values are missing in "
            + ", ".join(high_missing_cols)
            + "."
        )
        actions.append(
            "Investigate why these columns are largely empty before deciding whether to retain them."
        )

    numeric = df.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
    if numeric.shape[1] == 0:
        insights.append(
            "Numerical analysis: no numerical columns were found, so numerical distribution and correlation checks are unavailable."
        )
    else:
        skewed_cols = []
        for col in numeric.columns:
            values = numeric[col].dropna()
            if len(values) >= 3 and values.nunique() > 2:
                skew = values.skew()
                if pd.notna(skew) and abs(skew) >= 1:
                    skewed_cols.append((str(col), float(skew)))
        if skewed_cols:
            names = ", ".join(
                f"{name} (skew {value:.2f})" for name, value in skewed_cols
            )
            insights.append(
                "Distribution shape: strongly skewed numerical columns may include "
                + names
                + "."
            )
            actions.append(
                "Visualize skewed columns before choosing scaling or transformation methods; skewness alone does not mean the data is wrong."
            )
        else:
            insights.append(
                "Distribution shape: no strongly skewed numerical columns were detected by the simple absolute-skewness threshold of 1."
            )

        if numeric.shape[1] >= 2:
            corr = numeric.corr().abs()
            pairs = []
            for i, col_a in enumerate(corr.columns):
                for col_b in corr.columns[i + 1 :]:
                    value = corr.loc[col_a, col_b]
                    if pd.notna(value) and value >= 0.90:
                        pairs.append((str(col_a), str(col_b), float(value)))
            if pairs:
                shown_pairs = pairs[:10]
                pair_text = "; ".join(
                    f"{a} ↔ {b} ({value:.2f})" for a, b, value in shown_pairs
                )
                insights.append(
                    "Highly correlated numerical pairs (absolute correlation ≥ 0.90): "
                    + pair_text
                    + (
                        "; additional pairs omitted from this summary"
                        if len(pairs) > 10
                        else "."
                    )
                )
                actions.append(
                    "Review highly correlated feature pairs for redundancy and investigate whether any feature could leak information about a target. Correlation alone does not prove leakage."
                )
            else:
                insights.append(
                    "Correlation: no numerical feature pairs with absolute correlation of at least 0.90 were found."
                )

    st.subheader("3. Interpretation")
    for item in insights:
        st.markdown(f"- {item}")

    st.subheader("4. Suggested Action Plan")
    if actions:
        for idx, action in enumerate(actions, start=1):
            st.write(f"**{idx}.** {action}")
    else:
        st.success(
            "The basic checks did not identify a priority issue. Review the dataset context and validate it for your intended use."
        )

    st.caption(
        "These are rule-based statistical insights, not a guarantee that the dataset is correct or suitable for a particular model."
    )
    insights_report = [
        "DATADOCTOR — INTELLIGENT DATASET INSIGHTS",
        "=" * 44,
        f"Dataset: {uploaded_file.name}",
        f"Rows: {rows}",
        f"Columns: {cols}",
        f"Missing cells: {missing_total} ({missing_pct:.2f}%)",
        f"Duplicate rows: {duplicate_total} ({duplicate_pct:.2f}%)",
        "",
        "FINDINGS",
        *[f"- {item}" for item in insights],
        "",
        "SUGGESTED ACTIONS",
        *[f"{idx}. {action}" for idx, action in enumerate(actions, start=1)],
        "",
        "Note: Findings are generated by simple statistical rules and require human review.",
    ]
    st.download_button(
        "📄 Download Dataset Insights Report",
        data="\n".join(insights_report),
        file_name="datadoctor_intelligent_insights.txt",
        mime="text/plain",
        type="primary",
    )


# --------------------------------------------------
# BASELINE ML MODEL LAB
# --------------------------------------------------

elif page == "ML Model Lab":
    st.header("🧠 Baseline ML Model Lab")
    st.write(
        "Train and compare baseline machine-learning models on your uploaded CSV. "
        "The original dataset is not modified."
    )
    st.info(
        "Choose a target column that represents what you want to predict. "
        "Model scores are preliminary and depend on the dataset, split, and task."
    )

    if len(df) < 10:
        st.warning(
            "At least 10 rows are recommended for a meaningful train/test split."
        )
    elif len(df.columns) < 2:
        st.warning(
            "The dataset needs at least one feature column and one target column."
        )
    else:
        ml_task_lab = st.selectbox(
            "Prediction task",
            ["Classification", "Regression"],
            key="model_lab_task",
            help="Classification predicts categories; regression predicts numeric values.",
        )
        target_lab = st.selectbox(
            "Target column to predict",
            df.columns.tolist(),
            key="model_lab_target",
        )
        candidate_features = [col for col in df.columns if col != target_lab]
        features_lab = st.multiselect(
            "Input features",
            candidate_features,
            default=candidate_features,
            key="model_lab_features",
            help="The target column is excluded automatically to reduce direct target leakage.",
        )
        test_size_lab = st.slider(
            "Test data (%)",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="model_lab_test_size",
        )

        st.caption(
            "Categorical features are one-hot encoded, numerical features are median-imputed "
            "and scaled, and missing categorical values are filled with the most frequent value."
        )

        if st.button(
            "🚀 Train and Compare Baseline Models", type="primary", key="run_model_lab"
        ):
            if not features_lab:
                st.error("Select at least one input feature.")
            else:
                work = df[features_lab + [target_lab]].copy()
                work = work.replace([np.inf, -np.inf], np.nan)
                work = work.dropna(subset=[target_lab])

                if work.empty:
                    st.error("The selected target has no usable non-missing values.")
                elif work[target_lab].nunique(dropna=True) < 2:
                    st.error("The target must contain at least two distinct values.")
                elif ml_task_lab == "Regression" and not pd.api.types.is_numeric_dtype(
                    work[target_lab]
                ):
                    st.error(
                        "Regression requires a numerical target. Choose a numeric target or switch to Classification."
                    )
                elif (
                    ml_task_lab == "Classification" and work[target_lab].nunique() > 50
                ):
                    st.warning(
                        "The target has more than 50 distinct values. Confirm that it represents categories, "
                        "not a continuous measurement."
                    )
                else:
                    X = work[features_lab].copy()
                    y = work[target_lab].copy()

                    # Remove columns that are entirely empty or constant in the usable rows.
                    usable_features = [
                        col
                        for col in X.columns
                        if X[col].notna().any() and X[col].nunique(dropna=True) > 1
                    ]
                    X = X[usable_features]

                    if X.shape[1] == 0:
                        st.error(
                            "No usable feature columns remain after excluding empty or constant columns."
                        )
                    else:
                        numeric_features = X.select_dtypes(
                            include=["number"]
                        ).columns.tolist()
                        categorical_features = [
                            col for col in X.columns if col not in numeric_features
                        ]

                        transformers = []
                        if numeric_features:
                            numeric_pipeline = Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="median")),
                                    ("scaler", StandardScaler()),
                                ]
                            )
                            transformers.append(
                                ("numeric", numeric_pipeline, numeric_features)
                            )
                        if categorical_features:
                            categorical_pipeline = Pipeline(
                                steps=[
                                    (
                                        "imputer",
                                        SimpleImputer(strategy="most_frequent"),
                                    ),
                                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                                ]
                            )
                            transformers.append(
                                (
                                    "categorical",
                                    categorical_pipeline,
                                    categorical_features,
                                )
                            )

                        preprocessor = ColumnTransformer(transformers=transformers)

                        stratify_values = None
                        if ml_task_lab == "Classification":
                            class_counts = y.value_counts()
                            if class_counts.min() >= 2 and len(class_counts) <= max(
                                2, int(len(y) * (test_size_lab / 100))
                            ):
                                stratify_values = y

                        try:
                            X_train, X_test, y_train, y_test = train_test_split(
                                X,
                                y,
                                test_size=test_size_lab / 100,
                                random_state=42,
                                stratify=stratify_values,
                            )
                        except ValueError as split_error:
                            st.error(
                                "Could not create a reliable train/test split. "
                                "Try a larger dataset or a different test percentage."
                            )
                            st.caption(str(split_error))
                            X_train = X_test = y_train = y_test = None

                        if X_train is not None:
                            if ml_task_lab == "Classification":
                                model_candidates = [
                                    (
                                        "Logistic Regression",
                                        LogisticRegression(
                                            max_iter=1000, class_weight=None
                                        ),
                                    ),
                                    (
                                        "Random Forest",
                                        RandomForestClassifier(
                                            n_estimators=150,
                                            random_state=42,
                                            class_weight="balanced",
                                        ),
                                    ),
                                ]
                            else:
                                model_candidates = [
                                    ("Linear Regression", LinearRegression()),
                                    (
                                        "Random Forest",
                                        RandomForestRegressor(
                                            n_estimators=150, random_state=42
                                        ),
                                    ),
                                ]

                            results = []
                            fitted_models = []
                            progress = st.progress(
                                0, text="Preparing baseline models..."
                            )

                            for model_index, (model_name, estimator) in enumerate(
                                model_candidates, start=1
                            ):
                                pipeline = Pipeline(
                                    steps=[
                                        ("preprocessor", preprocessor),
                                        ("model", estimator),
                                    ]
                                )
                                try:
                                    pipeline.fit(X_train, y_train)
                                    predictions = pipeline.predict(X_test)

                                    if ml_task_lab == "Classification":
                                        metrics = {
                                            "Model": model_name,
                                            "Accuracy (%)": round(
                                                accuracy_score(y_test, predictions)
                                                * 100,
                                                2,
                                            ),
                                            "Precision (weighted)": round(
                                                precision_score(
                                                    y_test,
                                                    predictions,
                                                    average="weighted",
                                                    zero_division=0,
                                                ),
                                                4,
                                            ),
                                            "Recall (weighted)": round(
                                                recall_score(
                                                    y_test,
                                                    predictions,
                                                    average="weighted",
                                                    zero_division=0,
                                                ),
                                                4,
                                            ),
                                            "F1-score (weighted)": round(
                                                f1_score(
                                                    y_test,
                                                    predictions,
                                                    average="weighted",
                                                    zero_division=0,
                                                ),
                                                4,
                                            ),
                                        }
                                        sort_value = metrics["F1-score (weighted)"]
                                    else:
                                        rmse = float(
                                            np.sqrt(
                                                mean_squared_error(y_test, predictions)
                                            )
                                        )
                                        r2_value = (
                                            float(r2_score(y_test, predictions))
                                            if len(y_test) >= 2
                                            else float("nan")
                                        )
                                        metrics = {
                                            "Model": model_name,
                                            "MAE": round(
                                                float(
                                                    mean_absolute_error(
                                                        y_test, predictions
                                                    )
                                                ),
                                                4,
                                            ),
                                            "RMSE": round(rmse, 4),
                                            "R²": round(r2_value, 4)
                                            if np.isfinite(r2_value)
                                            else "N/A",
                                        }
                                        sort_value = -rmse

                                    results.append(metrics)
                                    fitted_models.append(
                                        (model_name, pipeline, predictions, sort_value)
                                    )
                                except Exception as model_error:
                                    st.warning(
                                        f"{model_name} could not be trained: {model_error}"
                                    )
                                progress.progress(
                                    model_index / len(model_candidates),
                                    text=f"Evaluated {model_name}",
                                )

                            progress.empty()

                            if not results:
                                st.error(
                                    "No baseline model could be trained on this dataset. Review the target and feature values."
                                )
                            else:
                                result_df = pd.DataFrame(results)
                                if ml_task_lab == "Classification":
                                    result_df = result_df.sort_values(
                                        "F1-score (weighted)", ascending=False
                                    )
                                    best_name = str(result_df.iloc[0]["Model"])
                                else:
                                    result_df = result_df.sort_values(
                                        "RMSE", ascending=True
                                    )
                                    best_name = str(result_df.iloc[0]["Model"])

                                st.session_state["model_lab_result"] = {
                                    "signature": dataset_signature,
                                    "task": ml_task_lab,
                                    "target": str(target_lab),
                                    "features": [str(c) for c in usable_features],
                                    "results": result_df.to_dict(orient="records"),
                                    "best_name": best_name,
                                }
                                st.session_state["model_lab_preview"] = {
                                    "signature": dataset_signature,
                                    "actual": y_test.reset_index(drop=True)
                                    .astype(str)
                                    .tolist(),
                                    "predicted": pd.Series(
                                        dict(
                                            (name, preds)
                                            for name, _, preds, _ in fitted_models
                                        )[best_name]
                                    )
                                    .astype(str)
                                    .tolist(),
                                    "best_name": best_name,
                                }

        saved_result = st.session_state.get("model_lab_result")
        saved_preview = st.session_state.get("model_lab_preview")
        if saved_result and saved_result.get("signature") == dataset_signature:
            st.divider()
            st.subheader("📊 Model Comparison")
            st.dataframe(
                pd.DataFrame(saved_result["results"]),
                hide_index=True,
                use_container_width=True,
            )
            st.success(
                f"Best baseline model on this test split: **{saved_result['best_name']}**"
            )

            chart_df = pd.DataFrame(saved_result["results"]).set_index("Model")
            if saved_result["task"] == "Classification":
                st.bar_chart(chart_df[["Accuracy (%)"]])
                st.caption(
                    "Models are ranked by weighted F1-score; the chart shows accuracy."
                )
            else:
                st.bar_chart(chart_df[["MAE", "RMSE"]])
                st.caption(
                    "Lower MAE and RMSE are generally better. R² can be negative on test data."
                )

            if saved_preview and saved_preview.get("signature") == dataset_signature:
                st.subheader("🔎 Prediction Preview")
                preview_df = pd.DataFrame(
                    {
                        "Actual": saved_preview["actual"],
                        "Predicted": saved_preview["predicted"],
                    }
                )
                st.dataframe(
                    preview_df.head(30), hide_index=True, use_container_width=True
                )
                st.caption(
                    "Preview shows up to 30 test-set predictions from the best-ranked baseline model."
                )

            report_text = [
                "DATADOCTOR — BASELINE ML MODEL REPORT",
                "=" * 42,
                f"Dataset: {uploaded_file.name}",
                f"Task: {saved_result['task']}",
                f"Target: {saved_result['target']}",
                f"Features used: {', '.join(saved_result['features'])}",
                f"Best baseline model: {saved_result['best_name']}",
                "",
                "MODEL COMPARISON",
                *pd.DataFrame(saved_result["results"])
                .to_string(index=False)
                .splitlines(),
                "",
                "Note: These are baseline results on one train/test split, not a guarantee of future performance.",
            ]
            st.download_button(
                "📥 Download Model Comparison Report",
                data="\n".join(report_text),
                file_name="datadoctor_baseline_ml_report.txt",
                mime="text/plain",
                type="primary",
                key="download_model_lab_report",
            )
        elif saved_result:
            st.info(
                "The uploaded dataset has changed. Train the models again to refresh these results."
            )

        st.caption(
            "Important: this lab performs a single train/test split. For serious model selection, use cross-validation, "
            "check data leakage, and evaluate on data representative of real use."
        )


# --------------------------------------------------
# REPORTS
# --------------------------------------------------

elif page == "Reports":
    st.header("Report Center")
    st.write("Generate a summary report for your uploaded dataset.")

    health_score = get_health_score(
        missing_percentage,
        duplicate_percentage,
        anomaly_flags.mean() * 100,
    )

    report = f"""
DATADOCTOR — DATASET HEALTH REPORT
=================================

Dataset file: {uploaded_file.name}

DATASET OVERVIEW
----------------
Total rows: {row_count}
Total columns: {column_count}
Numerical columns: {len(numeric_df.columns)}
Non-numerical columns: {len(categorical_df.columns)}

DATA QUALITY
------------
Missing cells: {missing_count}
Missing cells percentage: {missing_percentage:.2f}%
Duplicate rows: {duplicate_count}
Duplicate row percentage: {duplicate_percentage:.2f}%
Potential IQR outlier values: {outlier_count}

ANOMALY DETECTION
-----------------
Isolation Forest flagged records: {int(anomaly_flags.sum())}
Z-score flagged records: {int(zscore_flags.sum())}

HEALTH SCORE
------------
Dataset health score: {health_score}/100

NOTE
----
The score is a project-defined indicator.
Anomaly and outlier flags identify records for review and do not
necessarily mean that the records are incorrect.
"""

    st.text_area("Report Preview", report, height=350)

    st.download_button(
        "Download Text Report",
        data=report,
        file_name="datadoctor_health_report.txt",
        mime="text/plain",
        type="primary",
    )

    class info:
        ...

    st.download_button(
        "Download Dataset Profile",
        data=info.to_csv(index=False).encode("utf-8")
        if "info" in globals()
        else pd.DataFrame(
            {
                "Column": df.columns.astype(str),
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Missing Percentage": (df.isna().mean().values * 100).round(2),
                "Unique Values": df.nunique(dropna=True).values,
            }
        )
        .to_csv(index=False)
        .encode("utf-8"),
        file_name="datadoctor_dataset_profile.csv",
        mime="text/csv",
    )

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="DataDoctor", page_icon="🩺", layout="wide")

st.title("DataDoctor")
st.subheader("Intelligent Dataset Health Analyzer")
st.write(
    "Upload a CSV file to check its quality, detect unusual records, and clean your data."
)

uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])


def get_health_score(missing, duplicates, anomalies):
    score = 100
    score -= min(missing * 0.5, 40)
    score -= min(duplicates * 0.5, 25)
    score -= min(anomalies * 0.25, 20)
    return max(0, min(100, round(score)))


if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)

        if df.empty:
            st.error("The CSV file contains no data.")
            st.stop()

        st.success("Dataset uploaded successfully!")

        st.header("1. Dataset Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Rows", len(df))
        c2.metric("Total Columns", len(df.columns))
        c3.metric("Duplicate Rows", int(df.duplicated().sum()))
        c4.metric("Missing Cells", int(df.isna().sum().sum()))

        st.subheader("Dataset Preview")
        st.dataframe(df.head(100), use_container_width=True)

        st.subheader("Column Information")

        info = pd.DataFrame(
            {
                "Column": df.columns.astype(str),
                "Data Type": df.dtypes.astype(str).values,
                "Missing Values": df.isna().sum().values,
                "Missing Percentage": (df.isna().mean().values * 100).round(2),
            }
        )

        st.dataframe(info, use_container_width=True)

        st.header("2. Dataset Health Report")

        total_cells = df.shape[0] * df.shape[1]

        missing_percentage = (
            df.isna().sum().sum() / total_cells * 100 if total_cells else 0
        )

        duplicate_percentage = df.duplicated().sum() / len(df) * 100

        numeric_df = df.select_dtypes(include="number")
        outlier_count = 0

        for column in numeric_df.columns:
            values = numeric_df[column].dropna()

            if len(values) >= 4:
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                if iqr > 0:
                    outlier_count += int(
                        ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
                    )

        anomaly_flags = pd.Series(False, index=df.index)

        if len(df) >= 10 and not numeric_df.empty:
            model_data = numeric_df.replace([float("inf"), float("-inf")], float("nan"))

            model_data = model_data.dropna(axis=1, how="all")

            if not model_data.empty:
                model_data = model_data.fillna(model_data.median())
                model_data = model_data.fillna(0)

                model_data = model_data.loc[:, model_data.nunique() > 1]

                if not model_data.empty:
                    model = IsolationForest(
                        n_estimators=100, contamination="auto", random_state=42
                    )

                    predictions = model.fit_predict(model_data)

                    anomaly_flags = pd.Series(predictions == -1, index=df.index)

        anomaly_percentage = anomaly_flags.mean() * 100
        st.subheader("🤖 AI Anomaly Detection Results")

        flagged_count = int(anomaly_flags.sum())

        st.metric("ML-Flagged Records", flagged_count)

        if flagged_count > 0:
            st.warning("Potentially unusual records detected!")

            flagged_data = df.loc[anomaly_flags].copy()
            flagged_data["Anomaly Status"] = "Potential Anomaly"

            st.write("Records identified by the Isolation Forest model:")
            st.dataframe(flagged_data, use_container_width=True)

        else:
            st.info(
                "The model did not flag any unusual records. "
                "This does not guarantee that all records are normal."
            )

        health_score = get_health_score(
            missing_percentage, duplicate_percentage, anomaly_percentage
        )

        st.metric("Dataset Health Score", f"{health_score}/100")
        st.progress(health_score / 100)

        if health_score >= 80:
            st.success("Good data quality")
        elif health_score >= 50:
            st.warning("Data needs improvement")
        else:
            st.error("Several data-quality issues were detected")

        st.caption(
            "The health score is a project-defined indicator, "
            "not an industry-standard certification."
        )

        a, b, c = st.columns(3)
        a.metric("Missing Cells (%)", f"{missing_percentage:.2f}%")
        b.metric("Potential Outliers", outlier_count)
        c.metric("ML-Flagged Records", int(anomaly_flags.sum()))

        st.header("3. Visual Analysis")

        left, right = st.columns(2)

        with left:
            st.subheader("Missing Values by Column")
            missing_counts = df.isna().sum()
            missing_counts = missing_counts[missing_counts > 0]

            if not missing_counts.empty:
                fig, ax = plt.subplots()
                missing_counts.plot(kind="bar", ax=ax)
                ax.set_ylabel("Missing Cells")
                ax.set_xlabel("Column")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No missing values detected.")

        with right:
            st.subheader("Numerical Data Distribution")

            if not numeric_df.empty:
                selected = st.selectbox(
                    "Choose a numerical column", numeric_df.columns.tolist()
                )

                fig, ax = plt.subplots()
                numeric_df[selected].dropna().hist(bins=20, ax=ax)
                ax.set_xlabel(selected)
                ax.set_ylabel("Frequency")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("No numerical columns found.")

        st.header("4. Clean Your Dataset")

        method = st.selectbox(
            "Choose a missing-value handling method",
            [
                "Leave unchanged",
                "Remove rows with missing values",
                "Fill numerical values with median",
                "Fill values with mode",
            ],
        )

        remove_duplicates = st.checkbox("Remove duplicate rows", value=True)

        if st.button("Clean Dataset", type="primary"):
            cleaned = df.copy()

            if method == "Remove rows with missing values":
                cleaned = cleaned.dropna()

            elif method == "Fill numerical values with median":
                for column in cleaned.select_dtypes(include="number").columns:
                    median = cleaned[column].median()

                    if pd.notna(median):
                        cleaned[column] = cleaned[column].fillna(median)

            elif method == "Fill values with mode":
                for column in cleaned.columns:
                    modes = cleaned[column].mode(dropna=True)

                    if not modes.empty:
                        cleaned[column] = cleaned[column].fillna(modes.iloc[0])

            if remove_duplicates:
                cleaned = cleaned.drop_duplicates()

            st.session_state["cleaned_data"] = cleaned

        if "cleaned_data" in st.session_state:
            cleaned = st.session_state["cleaned_data"]

            st.success("Dataset cleaning completed!")
            st.subheader("Cleaned Dataset Preview")
            st.dataframe(cleaned.head(100), use_container_width=True)

            x, y = st.columns(2)
            x.metric("Original Rows", len(df))
            y.metric("Cleaned Rows", len(cleaned))

            st.download_button(
                "Download Cleaned CSV",
                data=cleaned.to_csv(index=False).encode("utf-8"),
                file_name="datadoctor_cleaned.csv",
                mime="text/csv",
            )

            report = f"""
DATADOCTOR - DATASET HEALTH REPORT
=================================

Original rows: {len(df)}
Total columns: {len(df.columns)}
Missing cells: {int(df.isna().sum().sum())}
Duplicate rows: {int(df.duplicated().sum())}
Potential numerical outliers: {outlier_count}
ML-flagged records: {int(anomaly_flags.sum())}
Dataset health score: {health_score}/100
Cleaned rows: {len(cleaned)}
Cleaning method: {method}
Duplicate removal enabled: {remove_duplicates}
"""

            st.download_button(
                "Download Health Report",
                data=report,
                file_name="datadoctor_report.txt",
                mime="text/plain",
            )

    except Exception as error:
        st.error("The file could not be analyzed.")
        st.exception(error)

else:
    st.info("Upload a CSV file to begin your analysis.")

    st.markdown("""
    ### Features
    - Dataset overview and quality checks
    - Missing-value and duplicate detection
    - Numerical outlier detection
    - Machine-learning anomaly detection
    - Data cleaning and downloadable reports
    """)

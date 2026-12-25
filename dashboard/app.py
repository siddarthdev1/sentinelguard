
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st
import os

# Configuration
ROOT = Path(__file__).resolve().parents[1]

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# Page configuration
st.set_page_config(
    page_title="SentinelGuard",
    page_icon="🛡️",
    layout="wide"
)

# Dashboard styling
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1 {
        color: #60A5FA;
        font-weight: 700;
    }

    div[data-testid="stMetric"] {
        background: #202938;
        border: 1px solid #354256;
        padding: 18px;
        border-radius: 12px;
    }

    div[data-testid="stMetricLabel"] {
        color: #B8C5D6;
    }

    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
    }

    div[data-testid="stButton"] button {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.title("🛡️ SentinelGuard")
st.subheader("Banking Fraud Intelligence Platform")
st.write(
    "Analyze transaction data using machine learning "
    "and identify potentially fraudulent transactions."
)

st.divider()

# Backend connection
try:
    response = requests.get(f"{API_URL}/health", timeout=3)
    api_online = response.status_code == 200
except requests.RequestException:
    api_online = False

if api_online:
    st.success("Backend API Connected")
else:
    st.error("Backend API Offline. Start FastAPI first.")

# Transaction input
st.header("Transaction Analysis")

# Load demo transaction
if st.button("Load Fraud Demo Transaction"):
    demo_path = ROOT / "data" / "raw" / "creditcard.csv"

    if demo_path.exists():
        try:
            demo_data = pd.read_csv(demo_path)

            fraud_demo = demo_data[
                demo_data["Class"] == 1
            ].iloc[[0]]

            st.session_state["transaction_data"] = (
                fraud_demo.drop(columns=["Class"])
            )
            st.session_state.pop("analysis_results", None)

            st.success("Fraud example loaded.")

        except (ValueError, IndexError, OSError) as error:
            st.error(f"Unable to load demo transaction: {error}")
    else:
        st.error("Demo dataset not found.")

# CSV upload
uploaded_file = st.file_uploader(
    "Upload your transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        transaction_data = pd.read_csv(uploaded_file)
        st.session_state["transaction_data"] = transaction_data
        st.session_state.pop("analysis_results", None)

    except Exception as error:
        st.error(f"Unable to read CSV: {error}")

# Preview and analyze
if "transaction_data" in st.session_state:

    data = st.session_state["transaction_data"]

    missing = [
        column for column in FEATURES
        if column not in data.columns
    ]

    if missing:
        st.error(f"Missing required columns: {missing}")

    elif data.empty:
        st.warning("The uploaded file contains no transactions.")

    else:
        data = data[FEATURES]

        st.subheader("Transaction Preview")
        st.dataframe(
            data.head(5),
            use_container_width=True,
            hide_index=True
        )

        if len(data) > 100:
            st.warning(
                "Only the first 100 transactions will be analyzed."
            )

        if st.button("Analyze Transactions", type="primary"):

            if not api_online:
                st.error("FastAPI is not connected.")

            else:
                results = []
                batch = data.head(100)

                progress = st.progress(0)
                status = st.empty()
                failed = False

                for position, (_, row) in enumerate(batch.iterrows()):
                    try:
                        response = requests.post(
                            f"{API_URL}/predict",
                            json={"features": row.tolist()},
                            timeout=30
                        )
                        response.raise_for_status()
                        prediction = response.json()

                        results.append({
                            "Transaction": position + 1,
                            "Status": prediction["status"],
                            "Fraud Probability": prediction[
                                "fraud_probability"
                            ],
                            "Threshold": prediction["threshold"]
                        })

                    except requests.RequestException as error:
                        st.error(f"Prediction failed: {error}")
                        failed = True
                        break

                    progress.progress(
                        (position + 1) / len(batch)
                    )
                    status.write(
                        f"Analyzed {position + 1} "
                        f"of {len(batch)} transactions"
                    )

                if results:
                    st.session_state["analysis_results"] = (
                        pd.DataFrame(results)
                    )

                    if failed:
                        st.warning(
                            "Showing results for transactions "
                            "successfully processed before the error."
                        )

# Results
if "analysis_results" in st.session_state:

    result_df = st.session_state["analysis_results"]

    fraud_count = int(
        (result_df["Status"] == "FRAUD").sum()
    )
    legitimate_count = int(
        (result_df["Status"] == "LEGITIMATE").sum()
    )

    total = len(result_df)
    fraud_rate = fraud_count / total * 100
    average_score = (
        result_df["Fraud Probability"].mean() * 100
    )

    st.divider()
    st.header("Analysis Results")

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", total)
    col2.metric("Fraud Detected", fraud_count)
    col3.metric("Fraud Rate", f"{fraud_rate:.2f}%")
    col4.metric("Average Fraud Score", f"{average_score:.2f}%")

    # Fraud distribution chart
    st.subheader("Transaction Distribution")

    chart_col, details_col = st.columns([1, 1])

    with chart_col:
        chart_data = pd.Series({
            "Fraud": fraud_count,
            "Legitimate": legitimate_count
        })

        # Remove categories with zero transactions
        chart_data = chart_data[chart_data > 0]

        fig, ax = plt.subplots(figsize=(5, 3))
        fig.patch.set_facecolor("#0E1117")
        ax.set_facecolor("#0E1117")

        ax.pie(
            chart_data.values,
            labels=chart_data.index,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white", "fontsize": 10},
            wedgeprops={
                "edgecolor": "#0E1117",
                "linewidth": 2
            }
        )

        ax.axis("equal")
        st.pyplot(fig)
        plt.close(fig)

    with details_col:
        st.markdown("#### Summary")
        st.write(f"**Total analyzed:** {total}")
        st.write(f"**Potential fraud:** {fraud_count}")
        st.write(f"**Legitimate:** {legitimate_count}")
        st.write(f"**Fraud rate:** {fraud_rate:.2f}%")

    # Prediction table
    st.subheader("Transaction Prediction Details")

    st.dataframe(
        result_df.style.format({
            "Fraud Probability": "{:.2%}",
            "Threshold": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Download report
    csv_data = result_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Analysis Report",
        data=csv_data,
        file_name="sentinelguard_report.csv",
        mime="text/csv"
    )

# Footer
st.divider()
st.caption(
    "SentinelGuard | AI-Powered Banking Fraud Detection"
)

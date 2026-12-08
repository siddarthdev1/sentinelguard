
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Configuration
ROOT = Path(__file__).resolve().parents[1]
API_URL = "http://127.0.0.1:8000"

FEATURES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# Page setup
st.set_page_config(
    page_title="SentinelGuard",
    page_icon="🛡️",
    layout="wide"
)

# Header
st.title("🛡️ SentinelGuard")
st.subheader("Banking Fraud Intelligence Platform")
st.write(
    "Analyze transaction data using machine learning "
    "and identify potentially fraudulent transactions."
)

st.divider()

# API connection
try:
    response = requests.get(f"{API_URL}/health", timeout=3)
    api_online = response.status_code == 200
except requests.RequestException:
    api_online = False

if api_online:
    st.success("Backend API Connected")
else:
    st.error("Backend API Offline. Start FastAPI first.")

# Demo transaction
st.header("Transaction Analysis")

if st.button("Load Fraud Demo Transaction"):
    demo_path = ROOT / "data" / "raw" / "creditcard.csv"

    if demo_path.exists():
        demo_data = pd.read_csv(demo_path)

        fraud_demo = demo_data[
            demo_data["Class"] == 1
        ].iloc[[0]]

        st.session_state["transaction_data"] = (
            fraud_demo.drop(columns=["Class"])
        )

        st.success("Fraud example loaded.")

# CSV upload
uploaded_file = st.file_uploader(
    "Or upload your transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:
    try:
        transaction_data = pd.read_csv(uploaded_file)
        st.session_state["transaction_data"] = transaction_data
    except Exception as error:
        st.error(f"Unable to read CSV: {error}")

# Display and analyze
if "transaction_data" in st.session_state:

    data = st.session_state["transaction_data"]

    missing = [col for col in FEATURES if col not in data.columns]

    if missing:
        st.error(f"Missing required columns: {missing}")

    elif data.empty:
        st.warning("No transactions found.")

    else:
        data = data[FEATURES]

        st.write("Transaction Preview")
        st.dataframe(data.head(5), use_container_width=True)

        if len(data) > 100:
            st.warning("Only the first 100 transactions will be analyzed.")

        if st.button("Analyze Transactions", type="primary"):

            if not api_online:
                st.error("FastAPI is not connected.")
            else:
                results = []
                batch = data.head(100)

                progress = st.progress(0)
                status = st.empty()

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
                        break

                    progress.progress((position + 1) / len(batch))
                    status.write(
                        f"Analyzed {position + 1} of {len(batch)} transactions"
                    )

                if results:
                    result_df = pd.DataFrame(results)

                    fraud_count = (
                        result_df["Status"] == "FRAUD"
                    ).sum()

                    legitimate_count = (
                        result_df["Status"] == "LEGITIMATE"
                    ).sum()

                    st.divider()
                    st.header("Analysis Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Analyzed", len(result_df))
                    col2.metric("Potential Fraud", int(fraud_count))
                    col3.metric("Legitimate", int(legitimate_count))

                    st.dataframe(
                        result_df,
                        use_container_width=True
                    )

                    csv = result_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        "Download Analysis Report",
                        data=csv,
                        file_name="sentinelguard_report.csv",
                        mime="text/csv"
                    )

st.divider()
st.caption("SentinelGuard | AI-Powered Banking Fraud Detection")

# SentinelGuard — Banking Fraud Detection & Explainable Risk Scoring

SentinelGuard is a machine-learning-based banking fraud detection prototype that analyzes credit card transactions and identifies potentially fraudulent activity. It provides fraud predictions through a FastAPI backend and an interactive Streamlit dashboard.

## Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Random Forest fraud classification
- Fraud probability scoring with a configurable decision threshold
- Model evaluation using Precision, Recall, F1-score, ROC-AUC and PR-AUC
- SHAP-based model explainability
- REST API built with FastAPI
- Interactive Streamlit dashboard
- CSV upload, transaction analysis and downloadable reports

## Technology Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn, XGBoost
- **Data Analysis:** Pandas, NumPy, Matplotlib, Seaborn
- **Explainability:** SHAP
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Streamlit
- **Version Control:** Git and GitHub

## Dataset

This project uses the Credit Card Fraud Detection dataset from Kaggle.

- Total original transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Features: Time, V1–V28, Amount
- Target: Class (0 = Legitimate, 1 = Fraud)

The V1–V28 features are anonymized PCA-transformed variables.

Download the dataset from Kaggle and place `creditcard.csv` inside:

`data/raw/creditcard.csv`

## Project Structure

```text
sentinelguard/
├── api/
│   └── main.py
├── dashboard/
│   └── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
├── src/
│   └── predict.py
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```
## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/siddarthdev1/sentinelguard.git
cd sentinelguard
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

The trained model artifacts are already included in this repository. You do not need to download the dataset or retrain the model to run the application.

Start the FastAPI backend:

```bash
uvicorn api.main:app --reload
```

API address: http://127.0.0.1:8000

Interactive API documentation: http://127.0.0.1:8000/docs

Open a second terminal, activate the virtual environment, and start Streamlit:

```bash
streamlit run dashboard/app.py
```

Dashboard address: http://localhost:8501

## Retraining the Model

If you want to explore the dataset or train the model again:

1. Download the Credit Card Fraud Detection dataset from Kaggle.
2. Place `creditcard.csv` inside `data/raw/`.
3. Run the notebooks in this order:
   - `01_eda.ipynb`
   - `02_preprocessing.ipynb`
   - `03_model_training.ipynb`

These notebooks perform data analysis, preprocessing, model training and evaluation, and generate model artifacts.

**Note:** Dataset files, processed data and intermediate model files are excluded from GitHub. The two model artifacts required to run the application (`final_model_bundle.joblib` and `scaler.joblib`) are included.
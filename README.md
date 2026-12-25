# SentinelGuard — Banking Fraud Detection & Explainable Risk Scoring

SentinelGuard is a machine-learning-based banking fraud detection prototype that identifies potentially fraudulent credit card transactions using a Random Forest classifier.

The application integrates a FastAPI backend with an interactive Streamlit dashboard to provide fraud predictions, risk scores and downloadable analysis reports.

## Features

- Exploratory Data Analysis (EDA)
- Data cleaning and preprocessing
- Random Forest fraud classification
- Fraud probability scoring
- Decision threshold-based classification
- Model evaluation and performance comparison
- SHAP-based model explainability
- REST API using FastAPI
- Interactive Streamlit dashboard
- CSV upload and transaction analysis
- Downloadable prediction reports

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn, XGBoost |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Explainability | SHAP |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Model Storage | Joblib |
| Version Control | Git, GitHub |

## Dataset

This project uses the Kaggle Credit Card Fraud Detection dataset.

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Input features: Time, V1–V28, Amount
- Target column: Class (0 = Legitimate, 1 = Fraud)

The V1–V28 features are anonymized PCA-transformed variables.

Dataset: [Credit Card Fraud Detection – Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset is not required to run the trained prediction application. It is required for model retraining and the built-in fraud demo transaction.

## Model Performance

The final Random Forest model was evaluated on a held-out test dataset.

| Metric | Result |
|---|---:|
| Precision | 96% |
| Recall | 71% |
| Fraud F1-score | 0.81 |
| PR-AUC | 0.8092 |
| ROC-AUC | 0.9193 |
| Decision Threshold | 0.46 |

Test results:
- Fraud cases detected: 67
- Fraud cases missed: 28
- False positives: 3

These results demonstrate the model's performance on the benchmark test dataset. They do not establish production-level banking reliability.

## System Architecture

1. Transaction data is uploaded through the Streamlit dashboard.
2. The dashboard sends transaction features to the FastAPI backend.
3. The prediction pipeline applies the trained scaler.
4. The Random Forest model generates a fraud score.
5. The score is compared against the decision threshold.
6. The dashboard displays the prediction and generates a downloadable report.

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
│   ├── final_model_bundle.joblib
│   ├── scaler.joblib
│   ├── model_comparison.csv
│   └── threshold_analysis.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   └── 03_model_training.ipynb
├── src/
│   └── predict.py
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

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / WSL:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

```bash
uvicorn api.main:app --reload
```

API: http://127.0.0.1:8000

API documentation: http://127.0.0.1:8000/docs

### 5. Start the Streamlit dashboard

Open a second terminal, activate the virtual environment and run:

```bash
streamlit run dashboard/app.py
```

Dashboard: http://localhost:8501

Keep both terminals running while using the application.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application status |
| GET | `/health` | Backend health check |
| POST | `/predict` | Predict transaction fraud |

The prediction endpoint accepts exactly 30 numerical transaction features in the dataset's feature order.

## Retraining the Model

To explore the dataset and retrain the model:

1. Download the Kaggle dataset.
2. Place `creditcard.csv` inside `data/raw/`.
3. Run the notebooks in sequence:

   - `01_eda.ipynb`
   - `02_preprocessing.ipynb`
   - `03_model_training.ipynb`

## Limitations

- This project is a prototype, not a production banking system.
- The dataset uses anonymized PCA-transformed features.
- The model does not directly use customer, merchant, device or location information.
- Fraud predictions do not automatically block transactions or notify customers.
- Further testing, monitoring, security controls and real-world validation are required before banking deployment.

## Author

**Siddarth**

GitHub: [siddarthdev1](https://github.com/siddarthdev1)

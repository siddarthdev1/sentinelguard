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

### 4. Prepare the dataset and generate model files

Download the Kaggle dataset and place it at `data/raw/creditcard.csv`.

Run the notebooks in this order:

1. `01_eda.ipynb`
2. `02_preprocessing.ipynb`
3. `03_model_training.ipynb`

These notebooks perform analysis, preprocessing, model training and evaluation, and generate the model artifacts required by the application.

**Important:** Dataset files, processed data and saved model artifacts are excluded from GitHub through `.gitignore`. You must download the dataset and generate the required model files locally before starting the application.

## Running the Application

Start the FastAPI backend:

```bash
uvicorn api.main:app --reload
```

API address: `http://127.0.0.1:8000`

Interactive API documentation: `http://127.0.0.1:8000/docs`

Open a second terminal, activate the virtual environment, and start Streamlit:

```bash
streamlit run dashboard/app.py
```

Dashboard address: `http://localhost:8501`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| POST | `/predict` | Predict transaction fraud |

The prediction endpoint accepts 30 transaction features in dataset order and returns the prediction status, fraud score and decision threshold.

## Model Evaluation

The selected Random Forest model was evaluated on an untouched test set using a decision threshold of 0.46.

| Metric | Result |
|---|---:|
| Precision | 0.96 |
| Recall | 0.71 |
| Fraud F1-score | 0.81 |
| PR-AUC | 0.8092 |
| ROC-AUC | 0.9193 |

These results are from the benchmark dataset and do not guarantee equivalent performance on real-world banking transactions.

## Limitations

- This is an academic machine learning prototype, not a production banking system.
- It does not connect to actual bank accounts or payment gateways.
- It does not block or authorize transactions.
- The dataset contains anonymized features and does not provide customer, merchant, device or location information.
- Production deployment would require additional security, monitoring, validation and integration work.

## Future Improvements

- Real-time transaction data integration
- Production-grade authentication and authorization
- Model monitoring and drift detection
- Improved explainability and reporting
- Cloud deployment and scalable infrastructure

## Author

**Siddarth**

GitHub: https://github.com/siddarthdev1

## License

This project is intended for educational and portfolio purposes.

from pathlib import Path

import joblib
import pandas as pd

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "final_model_bundle.joblib"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"

# Original dataset feature order
FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

# Load saved artifacts
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

model_bundle = joblib.load(MODEL_PATH)
model = model_bundle["model"]
THRESHOLD = float(model_bundle["threshold"])
scaler = joblib.load(SCALER_PATH)


def predict_transaction(features):
    """
    Accepts either:
    - A dictionary containing all 30 feature names and values
    - A list containing exactly 30 values in dataset order
    """

    if isinstance(features, dict):
        missing = [col for col in FEATURE_COLUMNS if col not in features]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        values = [features[col] for col in FEATURE_COLUMNS]

    elif isinstance(features, (list, tuple)):
        if len(features) != 30:
            raise ValueError("Exactly 30 feature values are required.")

        values = features

    else:
        raise TypeError("Features must be a dictionary or a list.")

    try:
        values = [float(value) for value in values]
    except (TypeError, ValueError):
        raise ValueError("All feature values must be numeric.")

    if not all(pd.notna(value) for value in values):
        raise ValueError("Feature values cannot contain NaN.")

    input_df = pd.DataFrame([values], columns=FEATURE_COLUMNS)

    # Apply the same scaler used during model training
    scaled_values = scaler.transform(input_df)

    scaled_input = pd.DataFrame(
        scaled_values,
        columns=FEATURE_COLUMNS
    )

    # Predict fraud probability
    fraud_probability = float(model.predict_proba(scaled_input)[0][1])

    prediction = int(fraud_probability >= THRESHOLD)

    return {
        "prediction": prediction,
        "status": "FRAUD" if prediction == 1 else "LEGITIMATE",
        "fraud_probability": round(fraud_probability, 4),
        "threshold": THRESHOLD
    }


from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import predict_transaction

app = FastAPI(
    title="SentinelGuard API",
    description="Banking Fraud Detection and Risk Scoring API",
    version="1.0.0"
)


class TransactionRequest(BaseModel):
    features: list[float] = Field(
        min_length=30,
        max_length=30,
        description="30 raw transaction features in dataset order"
    )


@app.get("/")
def home():
    return {
        "project": "SentinelGuard",
        "status": "running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
def predict(request: TransactionRequest):
    try:
        return predict_transaction(request.features)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail=str(error))

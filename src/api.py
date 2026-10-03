from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from features import build_features

app = FastAPI(title="Fraud Detection API")
artifact = joblib.load(Path(__file__).parent.parent / "model.joblib")
model = artifact["model"]
threshold = artifact["threshold"]


class Transaction(BaseModel):
    amount: float
    country: str
    hour: int
    merchant: str


@app.post("/score")
def score(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    prob = float(model.predict_proba(build_features(df))[0, 1])

    if prob >= threshold:
        decision = "block"
    elif prob >= threshold / 2:
        decision = "review"
    else:
        decision = "approve"

    return {"fraud_probability": round(prob, 4), "decision": decision}

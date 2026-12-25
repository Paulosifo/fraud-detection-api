from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI

from decision import decide
from features import build_features
from schemas import Transaction

app = FastAPI(title="Fraud Detection API")
artifact = joblib.load(Path(__file__).parent.parent / "model.joblib")
model = artifact["model"]
threshold = artifact["threshold"]


@app.post("/score")
def score(tx: Transaction):
    df = pd.DataFrame([tx.model_dump()])
    prob = float(model.predict_proba(build_features(df))[0, 1])
    return {"fraud_probability": round(prob, 4),
            "decision": decide(prob, threshold)}

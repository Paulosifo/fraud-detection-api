import pandas as pd

MERCHANTS = ["grocery", "restaurant", "transport", "electronics", "travel"]


def build_features(df):
    """Turn raw transaction columns into numbers a model can use."""
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"]
    out["hour"] = df["hour"]
    out["is_foreign"] = (df["country"] != "NG").astype(int)
    out["is_night"] = df["hour"].between(0, 5).astype(int)
    for m in MERCHANTS:
        out[f"merchant_{m}"] = (df["merchant"] == m).astype(int)
    return out

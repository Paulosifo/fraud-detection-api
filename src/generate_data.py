from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # fixed seed = same data every run
N = 20000
FRAUD_RATE = 0.02

MERCHANTS = ["grocery", "restaurant", "transport", "electronics", "travel"]
COUNTRIES = ["NG", "GB", "US", "DE"]


def make_data(n=N):
    is_fraud = rng.random(n) < FRAUD_RATE

    # Legit: mostly daytime and home country, but sometimes night/foreign/big
    legit = pd.DataFrame({
        "amount": np.round(rng.lognormal(3.8, 1.0, n), 2),
        "hour": np.where(rng.random(n) < 0.08,
                         rng.integers(0, 6, n), rng.integers(7, 23, n)),
        "country": rng.choice(COUNTRIES, n, p=[0.88, 0.05, 0.04, 0.03]),
        "merchant": rng.choice(MERCHANTS, n, p=[0.30, 0.22, 0.22, 0.16, 0.10]),
    })

    # Fraud: tends to be bigger, nightly, foreign, electronics/travel,
    # but many fraud cases look completely normal
    fraud = pd.DataFrame({
        "amount": np.round(rng.lognormal(4.8, 1.0, n), 2),
        "hour": np.where(rng.random(n) < 0.55,
                         rng.integers(0, 6, n), rng.integers(7, 23, n)),
        "country": rng.choice(COUNTRIES, n, p=[0.45, 0.20, 0.20, 0.15]),
        "merchant": rng.choice(MERCHANTS, n, p=[0.10, 0.10, 0.10, 0.40, 0.30]),
    })

    df = pd.DataFrame()
    for col in legit.columns:
        df[col] = np.where(is_fraud, fraud[col], legit[col])
    df["is_fraud"] = is_fraud.astype(int)
    return df


if __name__ == "__main__":
    data_dir = Path(__file__).parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    df = make_data()
    df.to_csv(data_dir / "transactions.csv", index=False)
    print(df.shape)
    print(df["is_fraud"].value_counts())

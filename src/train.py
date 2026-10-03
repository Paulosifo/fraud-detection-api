from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from features import build_features

ROOT = Path(__file__).parent.parent

# Business costs: missing fraud hurts far more than annoying a real customer
COST_MISSED_FRAUD = 100
COST_FALSE_BLOCK = 5

df = pd.read_csv(ROOT / "data" / "transactions.csv")
X = build_features(df)
y = df["is_fraud"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200, class_weight="balanced", random_state=42
)
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
y_true = y_test.values

# Pick the threshold that minimizes total business cost (not just accuracy)
best_t, best_cost = 0.5, float("inf")
for t in np.arange(0.05, 0.96, 0.05):
    pred = probs >= t
    missed = ((~pred) & (y_true == 1)).sum()
    false_blocks = (pred & (y_true == 0)).sum()
    cost = missed * COST_MISSED_FRAUD + false_blocks * COST_FALSE_BLOCK
    if cost < best_cost:
        best_t, best_cost = t, cost

print(f"Best threshold: {best_t:.2f} (total cost {best_cost})")
print(classification_report(y_true, probs >=
      best_t, target_names=["legit", "fraud"]))

joblib.dump({"model": model, "threshold": float(best_t)},
            ROOT / "model.joblib")
print("Saved model.joblib")

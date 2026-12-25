from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import build_features

ROOT = Path(__file__).parent.parent

# Business costs: missing fraud hurts far more than annoying a real customer
COST_MISSED_FRAUD = 100
COST_FALSE_BLOCK = 5

df = pd.read_csv(ROOT / "data" / "transactions.csv")
X = build_features(df)
y = df["is_fraud"]

# The test set is kept aside and only used for the final report
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic regression (baseline)": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000)),
    "Random forest (default)": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42),
    "Random forest (min 20 per leaf)": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=20, class_weight="balanced",
        random_state=42),
}

# Compare models with 5-fold cross-validation on the training data only
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_probs, cv_scores = {}, {}
for name, candidate in models.items():
    cv_probs[name] = cross_val_predict(
        candidate, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    cv_scores[name] = average_precision_score(y_train, cv_probs[name])
    print(f"{name}: cross-validation PR-AUC {cv_scores[name]:.3f}")

best_name = max(cv_scores, key=cv_scores.get)
print(f"Chosen model: {best_name}")


def total_cost(y_true, pred):
    missed = ((~pred) & (y_true == 1)).sum()
    false_blocks = (pred & (y_true == 0)).sum()
    return missed * COST_MISSED_FRAUD + false_blocks * COST_FALSE_BLOCK


# Pick the block threshold on training data, never on the test set
thresholds = np.arange(0.05, 0.96, 0.01)
costs = [total_cost(y_train.values, cv_probs[best_name] >= t)
         for t in thresholds]
threshold = float(thresholds[int(np.argmin(costs))])

model = models[best_name]
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
pred = probs >= threshold
print(f"\nBlock threshold: {threshold:.2f}")
print(f"Test PR-AUC: {average_precision_score(y_test, probs):.3f}")
print(f"Test cost: {total_cost(y_test.values, pred)} "
      f"(blocking nothing would cost {y_test.sum() * COST_MISSED_FRAUD})")
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, target_names=["legit", "fraud"]))

joblib.dump({"model": model, "threshold": threshold}, ROOT / "model.joblib")
print("Saved model.joblib")

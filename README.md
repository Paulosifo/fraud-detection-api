# Real-Time Card Fraud Detection API

A machine learning service that scores card transactions as approve / review / block.

## What it does
- Generates synthetic transaction data with realistic, overlapping fraud patterns
- Engineers features (amount, night-time, foreign country, merchant type)
- Trains a Random Forest classifier
- Chooses the decision threshold by business cost (a missed fraud costs 20x a false block)
- Serves predictions through a FastAPI endpoint
- Includes automated tests with pytest

## Results
On a held-out test set (2% fraud rate), the model reached [YOUR RECALL, e.g. 62%]
recall and [YOUR PRECISION, e.g. 20%] precision on the fraud class. The threshold
is tuned to favour catching fraud, accepting more false alarms.

Example: a $450 electronics purchase in the US at 3am returns
fraud_probability 0.85 and decision "block"; a $20 grocery purchase in NG at
2pm returns "approve".

## Run it
pip install pandas numpy scikit-learn fastapi uvicorn pytest httpx joblib
python src/generate_data.py
python src/train.py
uvicorn api:app --app-dir src --reload
Open http://127.0.0.1:8000/docs

## Tests
pytest

## Limitations
Data is synthetic, so real-world performance would differ. The model scores
each transaction in isolation. Next steps: per-customer features (transaction
velocity, spending history), model monitoring, authentication, and a dashboard.
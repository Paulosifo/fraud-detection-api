from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_normal_transaction_is_approved():
    r = client.post("/score", json={
        "amount": 20, "country": "NG", "hour": 14, "merchant": "grocery"})
    assert r.status_code == 200
    assert r.json()["decision"] == "approve"


def test_suspicious_transaction_is_flagged():
    r = client.post("/score", json={
        "amount": 450, "country": "US", "hour": 3, "merchant": "electronics"})
    assert r.json()["decision"] in ("review", "block")


def test_invalid_transaction_is_rejected():
    r = client.post("/score", json={
        "amount": -5, "country": "NG", "hour": 99, "merchant": "grocery"})
    assert r.status_code == 422

import pandas as pd
import pytest
from pydantic import ValidationError

from decision import decide
from features import build_features
from schemas import Transaction

VALID = {"amount": 20, "country": "NG", "hour": 14, "merchant": "grocery"}


def test_valid_transaction_is_accepted():
    assert Transaction(**VALID).amount == 20


@pytest.mark.parametrize("field, bad_value", [
    ("amount", -1),
    ("amount", 0),
    ("amount", float("inf")),
    ("hour", -1),
    ("hour", 24),
    ("country", "ng"),
    ("country", "Nigeria"),
    ("merchant", "casino"),
])
def test_bad_values_are_rejected(field, bad_value):
    with pytest.raises(ValidationError):
        Transaction(**{**VALID, field: bad_value})


@pytest.mark.parametrize("probability, expected", [
    (0.1, "approve"),
    (0.25, "review"),
    (0.5, "block"),
    (0.9, "block"),
])
def test_decision_boundaries(probability, expected):
    assert decide(probability, threshold=0.5) == expected


def test_features_flag_foreign_and_night():
    df = pd.DataFrame([{**VALID, "country": "US", "hour": 3}])
    row = build_features(df).iloc[0]
    assert row["is_foreign"] == 1
    assert row["is_night"] == 1
    assert row["merchant_grocery"] == 1

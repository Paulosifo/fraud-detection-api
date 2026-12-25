from typing import Literal

from pydantic import BaseModel, Field

from features import MERCHANTS


class Transaction(BaseModel):
    """A card transaction. Bad values are rejected before reaching the model."""

    amount: float = Field(gt=0, allow_inf_nan=False)
    country: str = Field(pattern="^[A-Z]{2}$", examples=["NG"])
    hour: int = Field(ge=0, le=23)
    merchant: Literal[tuple(MERCHANTS)]

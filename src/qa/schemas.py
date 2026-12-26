"""
RAG step 6c - The answer's shape (Lab 18): one-sentence claims, each number with one source.

From the professor (src/schemas.py): Answer -> Claim -> Number, and one reference per number.

Changed:
    - A number points to a fact_id (XBRL) or to a chunk_id plus the exact quote (filing text).
      calc_id, claim_id and the seller/management/web labels are gone.
    - The reference rule is checked by src/qa/lint.py, not by a validator that raises, so a bad
      number goes into the one regeneration instead of losing the whole reply.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, field_validator


class Number(BaseModel):
    value: float
    fact_id: Optional[str] = None
    chunk_id: Optional[str] = None
    quote: Optional[str] = None
    metric: Optional[str] = None         # text numbers only: set when it is the same item as a fact
    member: Optional[str] = None
    fiscal_year: Optional[int] = None

    @field_validator("fact_id", "chunk_id", "quote", "metric", "member", mode="before")
    @classmethod
    def blank_is_none(cls, v):
        return None if isinstance(v, str) and v.strip().lower() in ("", "null", "none") else v


class Claim(BaseModel):
    text: str
    numbers: list[Number] = []
    chunk_ids: list[str] = []            # the chunks that support the sentence


class Answer(BaseModel):
    claims: list[Claim] = []
    abstained: bool = False
    abstain_reason: Optional[str] = None

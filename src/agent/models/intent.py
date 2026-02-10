# src/agent/models/intent.py
"""Canonical intent classification types.

IntentResult is the ONLY intent type used across the pipeline.
No aliases, no abbreviations.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class IntentResult(BaseModel):
    """Output of intent classification.

    - ``intent``: dominant intent label (e.g. "code_help", "planning").
    - ``scores``: per-intent score breakdown — every component is inspectable.
    - ``confidence``: 0.0–1.0, derived from score distribution.
    """

    intent: str = Field(
        ..., description="Dominant intent label (behaviour switch, not response label)."
    )
    scores: dict[str, float] = Field(
        default_factory=dict,
        description="Per-intent score breakdown for explainability.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence in the dominant intent, derived from score distribution.",
    )

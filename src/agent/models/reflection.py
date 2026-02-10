# src/agent/models/reflection.py
"""Reflection data models — structured output, never prose."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ReflectionTrigger(str, Enum):
    """What caused this reflection to run."""

    POST_EXECUTION = "post_execution"
    OWNER_CORRECTION = "owner_correction"
    ERROR = "error"


class ReflectionOutcome(str, Enum):
    """Coarse outcome of the cycle being reflected on."""

    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"


class CorrectionItem(BaseModel):
    """A single correction identified by reflection."""

    target: str = Field(..., description="What should change (e.g. a memory ID, a behaviour).")
    old_value: str = Field(default="", description="Previous value or behaviour.")
    new_value: str = Field(default="", description="Corrected value or behaviour.")
    reason: str = Field(default="", description="Why this correction is needed.")


class ReflectionRecord(BaseModel):
    """Structured output of the reflection step.

    This is DATA, not prose.  It feeds back into SelfModel
    and optionally into long-term memory.
    """

    cycle_id: int
    trigger: ReflectionTrigger
    trace_summary: str = Field(
        default="", description="Factual summary of what happened this cycle."
    )
    outcome: ReflectionOutcome = ReflectionOutcome.SUCCESS
    corrections: list[CorrectionItem] = Field(default_factory=list)
    confidence_delta: float = Field(
        default=0.0,
        description="Adjustment to self-model confidence (+/-).",
    )

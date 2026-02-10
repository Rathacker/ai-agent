# src/agent/models/plan.py
"""Planning data models."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ActionType(str, Enum):
    """Enumeration of action dispatch targets."""

    TOOL = "tool"
    PLUGIN = "plugin"
    LLM = "llm"
    MEMORY = "memory"
    OUTPUT = "output"


class PlannedAction(BaseModel):
    """A single step in an execution plan."""

    action_id: str = Field(..., description="Unique identifier within the plan.")
    action_type: ActionType = Field(..., description="Dispatch target category.")
    name: str = Field(..., description="Human-readable action name.")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Parameters passed to the action handler."
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of actions that must complete before this one.",
    )
    description: str = Field(
        default="", description="Why this action is in the plan."
    )


class Plan(BaseModel):
    """An ordered, inspectable sequence of actions produced by the planner."""

    plan_id: str = Field(..., description="Unique plan identifier.")
    steps: list[PlannedAction] = Field(
        default_factory=list, description="Ordered list of planned actions."
    )
    rationale: str = Field(
        default="", description="Why this plan was chosen over alternatives."
    )


class ActionResult(BaseModel):
    """Outcome of executing a single PlannedAction."""

    action_id: str
    success: bool
    output: Any = None
    error: str | None = None
    duration_ms: int = 0


class ExecutionTrace(BaseModel):
    """Complete trace of a plan execution — input to reflection."""

    plan_id: str
    results: list[ActionResult] = Field(default_factory=list)
    has_errors: bool = False

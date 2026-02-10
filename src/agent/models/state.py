# src/agent/models/state.py
"""AgentState and SelfModel — the explicit, serialisable state of the agent.

All mutable state lives here.  No global singletons, no in-closure mutations.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from pydantic import BaseModel, Field

from agent.models.intent import IntentResult
from agent.models.memory_entry import MemoryEntry
from agent.models.plan import Plan
from agent.models.reflection import ReflectionRecord


class Capability(BaseModel):
    """A registered tool or plugin capability."""

    name: str
    description: str = ""
    source: str = Field(
        default="core", description="'core' or plugin name that provides it."
    )


class SelfModel(BaseModel):
    """The agent's structured knowledge about its own capabilities and performance.

    Read-only during execution; updated only during reflection.
    """

    capabilities: list[Capability] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    confidence_history: list[float] = Field(
        default_factory=list,
        description="Rolling window of recent confidence scores (most recent last).",
    )
    error_rate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Fraction of recent actions that triggered correction.",
    )

    def push_confidence(self, value: float, window_size: int = 20) -> None:
        """Append a confidence score and trim to window size."""
        self.confidence_history.append(value)
        if len(self.confidence_history) > window_size:
            self.confidence_history = self.confidence_history[-window_size:]

    @property
    def mean_confidence(self) -> float:
        if not self.confidence_history:
            return 0.0
        return sum(self.confidence_history) / len(self.confidence_history)


class PlannedActionRef(BaseModel):
    """Lightweight action reference for pending-actions list in AgentState."""

    action_id: str
    name: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class AgentState(BaseModel):
    """Single, serialisable root of all mutable agent state.

    Snapshot-able for crash recovery.  Cleared/reset per session.
    """

    session_id: str = Field(..., description="Unique per interaction session.")
    owner_id: str = Field(..., description="Bound at startup, immutable for session lifetime.")
    current_intent: IntentResult | None = None
    active_plan: Plan | None = None
    working_memory: list[MemoryEntry] = Field(default_factory=list)
    pending_actions: list[PlannedActionRef] = Field(default_factory=list)
    cycle_count: int = Field(default=0, ge=0)
    last_reflection: ReflectionRecord | None = None

    def next_cycle(self) -> None:
        """Advance to the next pipeline cycle — clears ephemeral state."""
        self.cycle_count += 1
        self.current_intent = None
        self.active_plan = None
        self.working_memory.clear()
        self.pending_actions.clear()
        # last_reflection is preserved for cross-cycle reference

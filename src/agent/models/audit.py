# src/agent/models/audit.py
"""AuditEvent schema — the single, consistent format for all log entries.

Every pipeline transition and every policy decision emits an AuditEvent.
Events are append-only to a local JSON-lines file.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AuditSeverity(str, Enum):
    """Log severity for audit events."""

    DEBUG = "debug"
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


def _new_event_id() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class AuditEvent(BaseModel):
    """Immutable audit record emitted at every pipeline transition.

    Constraints:
    - ``event_id`` is generated at write time; never reused.
    - ``inputs`` / ``outputs`` are capped at a configurable max size
      (default 4 KB serialised); truncated with ``_truncated: true``.
    - Append-only to local JSON-lines file; rotation by size or age.
    """

    event_id: str = Field(default_factory=_new_event_id, description="UUID, unique per event.")
    timestamp: datetime = Field(default_factory=_utcnow, description="UTC, millisecond precision.")
    session_id: str = Field(..., description="Links to AgentState.session_id.")
    cycle_id: int = Field(..., description="Which pipeline cycle.")
    step: str = Field(
        ...,
        description=(
            "Pipeline step name, e.g. 'intent_resolution', "
            "'policy_gate', 'execution'."
        ),
    )
    action: str = Field(
        ...,
        description=(
            "What happened, e.g. 'classify', 'deny', "
            "'invoke_tool', 'write_memory'."
        ),
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Serialised inputs to this step (redacted if sensitive).",
    )
    outputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Serialised outputs of this step.",
    )
    rationale: str | None = Field(
        default=None,
        description="Why this decision was made (human-readable, optional).",
    )
    severity: AuditSeverity = Field(default=AuditSeverity.INFO)
    error: str | None = Field(default=None, description="Error message if step failed.")
    duration_ms: int = Field(default=0, ge=0, description="Wall-clock time for this step.")

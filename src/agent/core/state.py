# src/agent/core/state.py
"""AgentState and SelfModel management — snapshot, restore, cycle advance.

This module re-exports the models and adds persistence helpers.
The actual dataclasses live in ``models/state.py`` (Layer 0).
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

from agent.models.state import AgentState, SelfModel


def new_session(owner_id: str) -> AgentState:
    """Create a fresh AgentState for a new session."""
    return AgentState(
        session_id=str(uuid.uuid4()),
        owner_id=owner_id,
    )


def snapshot(state: AgentState, path: Path) -> None:
    """Serialise state to a JSON file for crash recovery."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")


def restore(path: Path) -> AgentState:
    """Restore state from a JSON snapshot.

    Raises:
        FileNotFoundError: if the snapshot does not exist.
        pydantic.ValidationError: if the snapshot is malformed.
    """
    raw = path.read_text(encoding="utf-8")
    return AgentState.model_validate_json(raw)

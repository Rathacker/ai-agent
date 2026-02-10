# src/agent/models/memory_entry.py
"""Memory entry and correction data models."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field


class MemorySource(str, Enum):
    """Provenance of a memory entry — determines default trust level."""

    OWNER = "owner"           # 1.0 trust
    INFERRED = "inferred"     # 0.5–0.6 trust
    CORRECTED = "corrected"   # 1.0 trust (replacement for a deprecated entry)
    PLUGIN = "plugin"         # 0.4 trust


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class MemoryEntry(BaseModel):
    """A single unit of persistent memory."""

    id: str = Field(..., description="Unique memory identifier.")
    content: str = Field(..., description="The memorised content.")
    source: MemorySource = Field(..., description="How this memory was created.")
    created_at: datetime = Field(default_factory=_utcnow)
    last_accessed: datetime = Field(default_factory=_utcnow)
    access_count: int = Field(default=0, ge=0)
    relevance_tags: list[str] = Field(
        default_factory=list, description="Semantic tags for keyword retrieval."
    )
    embedding: list[float] | None = Field(
        default=None, description="Vector embedding; None if no vector store."
    )
    trust_level: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Trust score. Owner-sourced = 1.0.",
    )
    deprecated: bool = Field(
        default=False,
        description="Deprecated entries are excluded from retrieval by default.",
    )


class Correction(BaseModel):
    """Links a deprecated memory to its replacement."""

    correction_id: str
    deprecated_memory_id: str
    replacement_memory_id: str
    reason: str = ""
    created_at: datetime = Field(default_factory=_utcnow)


class MemoryWriteResult(BaseModel):
    """Outcome of writing to the memory backend."""

    success: bool
    memory_id: str
    error: str | None = None

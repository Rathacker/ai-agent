# src/agent/memory/manager.py
"""MemoryManager — read/write orchestration with relevance scoring.

Sits between the core and MemoryPort.  Adds scoring, write triggers,
deprecation logic, and access-count tracking.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from agent.config.settings import AgentSettings
from agent.models.memory_entry import (
    Correction,
    MemoryEntry,
    MemorySource,
    MemoryWriteResult,
)
from agent.memory.scoring import MemoryScorer, ScoredMemory
from agent.ports.memory_port import MemoryPort

logger = logging.getLogger(__name__)


class MemoryManager:
    """High-level memory orchestration.

    All memory reads and writes should go through this manager
    rather than calling MemoryPort directly.  The manager adds:
    - Relevance scoring on reads.
    - Access-count tracking.
    - Write-trigger validation.
    - Deprecation + correction linking.
    """

    def __init__(
        self,
        port: MemoryPort,
        settings: AgentSettings,
        *,
        vector_store_available: bool = False,
    ) -> None:
        self._port = port
        self._settings = settings
        self._scorer = MemoryScorer(settings, vector_store_available=vector_store_available)

    # ── Reads ───────────────────────────────────────────────────

    def query_scored(
        self,
        tags: list[str],
        *,
        limit: int = 10,
        query_embedding: list[float] | None = None,
    ) -> list[ScoredMemory]:
        """Query memory, score results, and return top-k with breakdowns."""
        raw = self._port.query(tags, limit=limit * 3)  # over-fetch, then score+trim
        if not raw:
            return []
        scored = self._scorer.score_batch(raw, tags, query_embedding, limit=limit)
        # Update access metadata for returned entries.
        for sm in scored:
            self._touch(sm.entry)
        return scored

    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        """Retrieve a single entry by ID."""
        entry = self._port.get_by_id(memory_id)
        if entry:
            self._touch(entry)
        return entry

    # ── Writes ──────────────────────────────────────────────────

    def remember(
        self,
        content: str,
        source: MemorySource,
        *,
        tags: list[str] | None = None,
        trust_level: float | None = None,
    ) -> MemoryWriteResult:
        """Write a new memory entry (explicit trigger)."""
        entry = MemoryEntry(
            id=str(uuid.uuid4()),
            content=content,
            source=source,
            relevance_tags=tags or [],
            trust_level=trust_level if trust_level is not None else self._default_trust(source),
        )
        result = self._port.write(entry)
        if result.success:
            logger.info("Memory written: id=%s source=%s", entry.id, source.value)
        else:
            logger.warning("Memory write failed: %s", result.error)
        return result

    def correct(
        self,
        deprecated_id: str,
        new_content: str,
        reason: str = "",
        *,
        tags: list[str] | None = None,
    ) -> tuple[Correction | None, MemoryWriteResult]:
        """Deprecate an old memory and write a replacement.

        Returns (Correction, MemoryWriteResult) on success,
        or (None, failed-result) if the old entry was not found.
        """
        old = self._port.get_by_id(deprecated_id)
        if old is None:
            return None, MemoryWriteResult(success=False, memory_id=deprecated_id, error="Not found.")

        self._port.deprecate(deprecated_id)

        new_entry = MemoryEntry(
            id=str(uuid.uuid4()),
            content=new_content,
            source=MemorySource.CORRECTED,
            relevance_tags=tags or old.relevance_tags,
            trust_level=1.0,
        )
        result = self._port.write(new_entry)

        correction = Correction(
            correction_id=str(uuid.uuid4()),
            deprecated_memory_id=deprecated_id,
            replacement_memory_id=new_entry.id,
            reason=reason,
        )
        logger.info(
            "Correction applied: %s → %s (reason: %s)",
            deprecated_id,
            new_entry.id,
            reason,
        )
        return correction, result

    # ── Private ─────────────────────────────────────────────────

    def _touch(self, entry: MemoryEntry) -> None:
        """Update access metadata on a read hit."""
        entry.last_accessed = datetime.now(timezone.utc)
        entry.access_count += 1
        # Best-effort write-back; failure is non-critical.
        try:
            self._port.write(entry)
        except Exception:
            pass

    @staticmethod
    def _default_trust(source: MemorySource) -> float:
        return {
            MemorySource.OWNER: 1.0,
            MemorySource.CORRECTED: 1.0,
            MemorySource.INFERRED: 0.6,
            MemorySource.PLUGIN: 0.4,
        }.get(source, 0.5)

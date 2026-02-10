# src/agent/ports/memory_port.py
"""MemoryPort — abstraction over any memory backend.

Implementations may be SQLite, JSON-lines, ChromaDB, etc.
The core never knows the storage backend.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from agent.models.memory_entry import MemoryEntry, MemoryWriteResult


class MemoryPort(ABC):
    """Abstract interface for persistent memory storage.

    Implementations live in ``adapters/memory/``.
    """

    @abstractmethod
    def query(
        self,
        tags: list[str],
        *,
        limit: int = 10,
        include_deprecated: bool = False,
    ) -> list[MemoryEntry]:
        """Retrieve memory entries matching the given tags.

        Args:
            tags: Semantic tags to match against ``relevance_tags``.
            limit: Maximum number of entries to return.
            include_deprecated: If True, include deprecated entries.

        Returns:
            Matching entries, unscored (scoring is done by ``memory/scoring``).
        """

    @abstractmethod
    def write(self, entry: MemoryEntry) -> MemoryWriteResult:
        """Persist a memory entry.

        Returns a result indicating success/failure.
        """

    @abstractmethod
    def deprecate(self, memory_id: str) -> bool:
        """Mark a memory entry as deprecated (soft-delete).

        Returns True if the entry existed and was deprecated.
        """

    @abstractmethod
    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        """Retrieve a single entry by its ID, or None if not found."""

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the memory backend is reachable."""

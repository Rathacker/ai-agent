# src/agent/adapters/memory/jsonl_adapter.py
"""JSON-lines memory backend — simpler fallback for minimal setups.

Implements MemoryPort using a single .jsonl file.
Every line is a serialised MemoryEntry.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from agent.models.memory_entry import MemoryEntry, MemoryWriteResult
from agent.ports.memory_port import MemoryPort

logger = logging.getLogger(__name__)


class JSONLMemoryAdapter(MemoryPort):
    """Append-only JSON-lines file backend.

    Trade-offs vs SQLite:
    - Simpler (no SQL, no library).
    - Slower on reads (full scan).
    - Good for small memory sets or debugging.
    """

    def __init__(self, path: str | Path = "data/memory.jsonl") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._path.touch()

    def query(
        self,
        tags: list[str],
        *,
        limit: int = 10,
        include_deprecated: bool = False,
    ) -> list[MemoryEntry]:
        entries = self._load_all()
        tag_set = set(t.lower() for t in tags)
        results: list[MemoryEntry] = []
        for entry in entries:
            if not include_deprecated and entry.deprecated:
                continue
            entry_tags = set(t.lower() for t in entry.relevance_tags)
            if tag_set & entry_tags:
                results.append(entry)
        # Sort by last_accessed descending.
        results.sort(key=lambda e: e.last_accessed, reverse=True)
        return results[:limit]

    def write(self, entry: MemoryEntry) -> MemoryWriteResult:
        try:
            # Load, upsert, rewrite.
            entries = self._load_all()
            updated = False
            for i, existing in enumerate(entries):
                if existing.id == entry.id:
                    entries[i] = entry
                    updated = True
                    break
            if not updated:
                entries.append(entry)
            self._save_all(entries)
            return MemoryWriteResult(success=True, memory_id=entry.id)
        except Exception as exc:
            logger.exception("JSONL write failed for %s.", entry.id)
            return MemoryWriteResult(success=False, memory_id=entry.id, error=str(exc))

    def deprecate(self, memory_id: str) -> bool:
        entries = self._load_all()
        for entry in entries:
            if entry.id == memory_id:
                entry.deprecated = True
                self._save_all(entries)
                return True
        return False

    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        for entry in self._load_all():
            if entry.id == memory_id:
                return entry
        return None

    def is_available(self) -> bool:
        return self._path.exists()

    # ── Private ─────────────────────────────────────────────────

    def _load_all(self) -> list[MemoryEntry]:
        entries: list[MemoryEntry] = []
        try:
            for line in self._path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    entries.append(MemoryEntry.model_validate_json(line))
        except Exception:
            logger.warning("Failed to load JSONL memory file.", exc_info=True)
        return entries

    def _save_all(self, entries: list[MemoryEntry]) -> None:
        lines = [e.model_dump_json() for e in entries]
        self._path.write_text("\n".join(lines) + "\n", encoding="utf-8")

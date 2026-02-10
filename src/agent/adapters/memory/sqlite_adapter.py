# src/agent/adapters/memory/sqlite_adapter.py
"""SQLite memory backend — default local persistence.

Implements MemoryPort using a single SQLite database.
No external dependencies beyond the standard library.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from agent.models.memory_entry import MemoryEntry, MemorySource, MemoryWriteResult
from agent.ports.memory_port import MemoryPort

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id           TEXT PRIMARY KEY,
    content      TEXT NOT NULL,
    source       TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    access_count INTEGER DEFAULT 0,
    relevance_tags TEXT DEFAULT '[]',
    embedding    TEXT,
    trust_level  REAL DEFAULT 0.5,
    deprecated   INTEGER DEFAULT 0
);
"""


class SQLiteMemoryAdapter(MemoryPort):
    """SQLite-backed implementation of MemoryPort."""

    def __init__(self, db_path: str | Path = "data/memory.db") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def query(
        self,
        tags: list[str],
        *,
        limit: int = 10,
        include_deprecated: bool = False,
    ) -> list[MemoryEntry]:
        sql = "SELECT * FROM memories"
        conditions: list[str] = []
        params: list[str] = []

        if not include_deprecated:
            conditions.append("deprecated = 0")

        if tags:
            # Match any tag present in the relevance_tags JSON array.
            tag_clauses = []
            for tag in tags:
                tag_clauses.append("relevance_tags LIKE ?")
                params.append(f"%{tag}%")
            conditions.append(f"({' OR '.join(tag_clauses)})")

        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY last_accessed DESC LIMIT ?"
        params.append(str(limit))

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def write(self, entry: MemoryEntry) -> MemoryWriteResult:
        try:
            self._conn.execute(
                """INSERT OR REPLACE INTO memories
                   (id, content, source, created_at, last_accessed,
                    access_count, relevance_tags, embedding, trust_level, deprecated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.id,
                    entry.content,
                    entry.source.value,
                    entry.created_at.isoformat(),
                    entry.last_accessed.isoformat(),
                    entry.access_count,
                    json.dumps(entry.relevance_tags),
                    json.dumps(entry.embedding) if entry.embedding else None,
                    entry.trust_level,
                    int(entry.deprecated),
                ),
            )
            self._conn.commit()
            return MemoryWriteResult(success=True, memory_id=entry.id)
        except Exception as exc:
            logger.exception("SQLite write failed for %s.", entry.id)
            return MemoryWriteResult(success=False, memory_id=entry.id, error=str(exc))

    def deprecate(self, memory_id: str) -> bool:
        cursor = self._conn.execute(
            "UPDATE memories SET deprecated = 1 WHERE id = ?", (memory_id,)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def get_by_id(self, memory_id: str) -> MemoryEntry | None:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (memory_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def is_available(self) -> bool:
        try:
            self._conn.execute("SELECT 1")
            return True
        except Exception:
            return False

    def close(self) -> None:
        self._conn.close()

    # ── Private ─────────────────────────────────────────────────

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=row["id"],
            content=row["content"],
            source=MemorySource(row["source"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            access_count=row["access_count"],
            relevance_tags=json.loads(row["relevance_tags"]),
            embedding=json.loads(row["embedding"]) if row["embedding"] else None,
            trust_level=row["trust_level"],
            deprecated=bool(row["deprecated"]),
        )

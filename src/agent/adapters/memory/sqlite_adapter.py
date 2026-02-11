# src/agent/adapters/memory/sqlite_adapter.py
"""SQLite memory backend — default local persistence.

Implements MemoryPort using a single SQLite database with normalised
tag storage (many-to-many: memories ↔ memory_tags ↔ tags).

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

# ── Normalised schema ───────────────────────────────────────────

_SCHEMA_MEMORIES = """
CREATE TABLE IF NOT EXISTS memories (
    id            TEXT PRIMARY KEY,
    content       TEXT NOT NULL,
    source        TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    access_count  INTEGER DEFAULT 0,
    embedding     TEXT,
    trust_level   REAL DEFAULT 0.5,
    deprecated    INTEGER DEFAULT 0
);
"""

_SCHEMA_TAGS = """
CREATE TABLE IF NOT EXISTS tags (
    id   INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL
);
"""

_SCHEMA_MEMORY_TAGS = """
CREATE TABLE IF NOT EXISTS memory_tags (
    memory_id TEXT    NOT NULL REFERENCES memories(id) ON DELETE CASCADE,
    tag_id    INTEGER NOT NULL REFERENCES tags(id)     ON DELETE CASCADE,
    PRIMARY KEY (memory_id, tag_id)
);
"""

_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_tags_name ON tags(name);",
    "CREATE INDEX IF NOT EXISTS idx_memory_tags_tag ON memory_tags(tag_id);",
    "CREATE INDEX IF NOT EXISTS idx_memory_tags_memory ON memory_tags(memory_id);",
]


class SQLiteMemoryAdapter(MemoryPort):
    """SQLite-backed implementation of MemoryPort.

    Tags are stored in a normalised many-to-many relation, enabling
    exact-match queries via indexed JOINs instead of LIKE '%…%'.
    """

    def __init__(self, db_path: str | Path = "data/memory.db") -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path))
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    # ── MemoryPort interface ────────────────────────────────────

    def query(
        self,
        tags: list[str],
        *,
        limit: int = 10,
        include_deprecated: bool = False,
    ) -> list[MemoryEntry]:
        if not tags:
            # No tags → return most recent entries.
            sql = "SELECT * FROM memories"
            params: list[str | int] = []
            if not include_deprecated:
                sql += " WHERE deprecated = 0"
            sql += " ORDER BY last_accessed DESC LIMIT ?"
            params.append(limit)
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_entry(row) for row in rows]

        # Exact-match tag query via normalised JOIN.
        lowered = [t.lower() for t in tags]
        placeholders = ", ".join("?" for _ in lowered)
        sql = f"""
            SELECT DISTINCT m.*
            FROM memories m
            JOIN memory_tags mt ON m.id = mt.memory_id
            JOIN tags t         ON mt.tag_id = t.id
            WHERE LOWER(t.name) IN ({placeholders})
        """
        params = list(lowered)  # type: ignore[assignment]

        if not include_deprecated:
            sql += " AND m.deprecated = 0"

        sql += " ORDER BY m.last_accessed DESC LIMIT ?"
        params.append(limit)  # type: ignore[arg-type]

        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def write(self, entry: MemoryEntry) -> MemoryWriteResult:
        try:
            with self._conn:
                # Upsert the memory row.
                self._conn.execute(
                    """INSERT OR REPLACE INTO memories
                       (id, content, source, created_at, last_accessed,
                        access_count, embedding, trust_level, deprecated)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        entry.id,
                        entry.content,
                        entry.source.value,
                        entry.created_at.isoformat(),
                        entry.last_accessed.isoformat(),
                        entry.access_count,
                        json.dumps(entry.embedding) if entry.embedding else None,
                        entry.trust_level,
                        int(entry.deprecated),
                    ),
                )

                # Replace tag associations: delete old, insert new.
                self._conn.execute(
                    "DELETE FROM memory_tags WHERE memory_id = ?",
                    (entry.id,),
                )
                self._upsert_tags(entry.id, entry.relevance_tags)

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
        """Close the underlying database connection."""
        self._conn.close()

    # ── Private ─────────────────────────────────────────────────

    def _init_schema(self) -> None:
        """Create tables + indexes, and migrate from legacy schema if needed."""
        needs_migration = self._has_legacy_schema()

        # Create tags table first (no FK issues, always safe).
        self._conn.execute(_SCHEMA_TAGS)
        self._conn.commit()

        tag_map: dict[str, list[str]] = {}
        if needs_migration:
            # Extract tags and rebuild memories table (drops legacy column).
            # memory_tags must NOT exist yet — SQLite rewrites its FK
            # references when memories is renamed, breaking the schema.
            tag_map = self._migrate_from_legacy()

        # Now safe to create memory_tags (memories table is final).
        self._conn.execute(_SCHEMA_MEMORIES)
        self._conn.execute(_SCHEMA_MEMORY_TAGS)
        for idx_sql in _INDEXES:
            self._conn.execute(idx_sql)
        self._conn.commit()

        # Insert migrated tags into the normalised junction table.
        if tag_map:
            for memory_id, tags in tag_map.items():
                self._upsert_tags(memory_id, tags)
            self._conn.commit()

    def _has_legacy_schema(self) -> bool:
        """Check if the old `relevance_tags` TEXT column exists."""
        try:
            cursor = self._conn.execute("PRAGMA table_info(memories)")
            columns = {row[1] for row in cursor.fetchall()}
            return "relevance_tags" in columns
        except Exception:
            return False

    def _migrate_from_legacy(self) -> dict[str, list[str]]:
        """Migrate tag data from the legacy TEXT column to normalised tables.

        Returns a mapping of memory_id -> tags for insertion after
        memory_tags table is created.
        """
        logger.info("Migrating SQLite memory tags from TEXT column to normalised schema…")

        tag_map: dict[str, list[str]] = {}

        try:
            # Step 1: Extract tag data from the legacy column.
            rows = self._conn.execute(
                "SELECT id, relevance_tags FROM memories WHERE relevance_tags IS NOT NULL"
            ).fetchall()

            for row in rows:
                memory_id = row[0]
                raw_tags = row[1]
                try:
                    tags = json.loads(raw_tags) if raw_tags else []
                except (json.JSONDecodeError, TypeError):
                    tags = []
                if tags:
                    tag_map[memory_id] = tags

            # Step 2: Rebuild memories table without the legacy column.
            # executescript auto-commits each statement.
            self._conn.executescript("""
                ALTER TABLE memories RENAME TO _memories_old;

                CREATE TABLE memories (
                    id            TEXT PRIMARY KEY,
                    content       TEXT NOT NULL,
                    source        TEXT NOT NULL,
                    created_at    TEXT NOT NULL,
                    last_accessed TEXT NOT NULL,
                    access_count  INTEGER DEFAULT 0,
                    embedding     TEXT,
                    trust_level   REAL DEFAULT 0.5,
                    deprecated    INTEGER DEFAULT 0
                );

                INSERT INTO memories (id, content, source, created_at, last_accessed,
                                      access_count, embedding, trust_level, deprecated)
                SELECT id, content, source, created_at, last_accessed,
                       access_count, embedding, trust_level, deprecated
                FROM _memories_old;

                DROP TABLE _memories_old;
            """)

            logger.info(
                "Legacy table rebuilt; %d entries with tags to migrate.", len(tag_map)
            )

        except Exception:
            logger.exception("Tag migration failed; legacy column may remain.")

        return tag_map

    def _upsert_tags(self, memory_id: str, tags: list[str]) -> None:
        """Insert tags (if new) and link them to the memory entry."""
        for tag in tags:
            tag_lower = tag.strip().lower()
            if not tag_lower:
                continue
            # INSERT OR IGNORE ensures the tag exists; then fetch its id.
            self._conn.execute(
                "INSERT OR IGNORE INTO tags (name) VALUES (?)",
                (tag_lower,),
            )
            tag_row = self._conn.execute(
                "SELECT id FROM tags WHERE name = ?", (tag_lower,)
            ).fetchone()
            if tag_row:
                self._conn.execute(
                    "INSERT OR IGNORE INTO memory_tags (memory_id, tag_id) VALUES (?, ?)",
                    (memory_id, tag_row[0]),
                )

    def _load_tags(self, memory_id: str) -> list[str]:
        """Load all tags for a memory entry."""
        rows = self._conn.execute(
            """SELECT t.name FROM tags t
               JOIN memory_tags mt ON t.id = mt.tag_id
               WHERE mt.memory_id = ?""",
            (memory_id,),
        ).fetchall()
        return [row[0] for row in rows]

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        """Convert a database row + its tags into a MemoryEntry."""
        memory_id = row["id"]
        tags = self._load_tags(memory_id)

        return MemoryEntry(
            id=memory_id,
            content=row["content"],
            source=MemorySource(row["source"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            access_count=row["access_count"],
            relevance_tags=tags,
            embedding=json.loads(row["embedding"]) if row["embedding"] else None,
            trust_level=row["trust_level"],
            deprecated=bool(row["deprecated"]),
        )

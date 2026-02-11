# tests/test_sqlite_memory.py
"""Tests for SQLiteMemoryAdapter with normalised tag schema.

Covers:
- Schema creation and table structure
- Exact-match tag queries (no partial matches)
- Write/upsert with tag normalisation
- Deprecation and retrieval
- Migration from legacy TEXT-column schema
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from agent.adapters.memory.sqlite_adapter import SQLiteMemoryAdapter
from agent.models.memory_entry import MemoryEntry, MemorySource


def _make_entry(
    id: str = "mem-1",
    content: str = "test content",
    source: MemorySource = MemorySource.OWNER,
    tags: list[str] | None = None,
    deprecated: bool = False,
) -> MemoryEntry:
    """Helper to build a MemoryEntry."""
    return MemoryEntry(
        id=id,
        content=content,
        source=source,
        relevance_tags=tags or [],
        deprecated=deprecated,
    )


class TestSQLiteSchema(unittest.TestCase):
    """Verify the normalised schema is created correctly."""

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.adapter = SQLiteMemoryAdapter(db_path=self._tmp.name)

    def tearDown(self) -> None:
        self.adapter.close()
        Path(self._tmp.name).unlink(missing_ok=True)

    def test_memories_table_exists(self) -> None:
        tables = self._get_tables()
        self.assertIn("memories", tables)

    def test_tags_table_exists(self) -> None:
        tables = self._get_tables()
        self.assertIn("tags", tables)

    def test_memory_tags_table_exists(self) -> None:
        tables = self._get_tables()
        self.assertIn("memory_tags", tables)

    def test_memories_has_no_relevance_tags_column(self) -> None:
        """The normalised schema must NOT have the legacy TEXT column."""
        columns = self._get_columns("memories")
        self.assertNotIn("relevance_tags", columns)

    def test_indexes_created(self) -> None:
        indexes = self._get_indexes()
        self.assertIn("idx_tags_name", indexes)
        self.assertIn("idx_memory_tags_tag", indexes)
        self.assertIn("idx_memory_tags_memory", indexes)

    def _get_tables(self) -> set[str]:
        rows = self.adapter._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
        return {r[0] for r in rows}

    def _get_columns(self, table: str) -> set[str]:
        rows = self.adapter._conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {r[1] for r in rows}

    def _get_indexes(self) -> set[str]:
        rows = self.adapter._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
        return {r[0] for r in rows}


class TestTagQueries(unittest.TestCase):
    """Tag queries must be exact-match, not substring."""

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.adapter = SQLiteMemoryAdapter(db_path=self._tmp.name)

    def tearDown(self) -> None:
        self.adapter.close()
        Path(self._tmp.name).unlink(missing_ok=True)

    def test_exact_tag_match(self) -> None:
        """Searching for 'art' must NOT match entries tagged 'party'."""
        self.adapter.write(_make_entry(id="m1", tags=["art", "design"]))
        self.adapter.write(_make_entry(id="m2", tags=["party", "event"]))

        results = self.adapter.query(["art"])
        ids = {e.id for e in results}
        self.assertIn("m1", ids)
        self.assertNotIn("m2", ids, "Substring match: 'art' matched 'party'")

    def test_case_insensitive_match(self) -> None:
        """Tags should match case-insensitively."""
        self.adapter.write(_make_entry(id="m1", tags=["Python"]))
        results = self.adapter.query(["python"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, "m1")

    def test_multiple_tags_or_match(self) -> None:
        """Querying multiple tags returns entries matching ANY tag."""
        self.adapter.write(_make_entry(id="m1", tags=["coding"]))
        self.adapter.write(_make_entry(id="m2", tags=["music"]))
        self.adapter.write(_make_entry(id="m3", tags=["unrelated"]))

        results = self.adapter.query(["coding", "music"])
        ids = {e.id for e in results}
        self.assertIn("m1", ids)
        self.assertIn("m2", ids)
        self.assertNotIn("m3", ids)

    def test_no_tags_returns_recent(self) -> None:
        """Empty tag list returns most recent entries."""
        self.adapter.write(_make_entry(id="m1", tags=["a"]))
        results = self.adapter.query([])
        self.assertEqual(len(results), 1)

    def test_deprecated_excluded_by_default(self) -> None:
        self.adapter.write(_make_entry(id="m1", tags=["test"], deprecated=False))
        self.adapter.write(_make_entry(id="m2", tags=["test"], deprecated=True))

        results = self.adapter.query(["test"])
        ids = {e.id for e in results}
        self.assertIn("m1", ids)
        self.assertNotIn("m2", ids)

    def test_deprecated_included_when_requested(self) -> None:
        self.adapter.write(_make_entry(id="m1", tags=["test"], deprecated=True))
        results = self.adapter.query(["test"], include_deprecated=True)
        self.assertEqual(len(results), 1)

    def test_limit_respected(self) -> None:
        for i in range(5):
            self.adapter.write(_make_entry(id=f"m{i}", tags=["common"]))
        results = self.adapter.query(["common"], limit=3)
        self.assertEqual(len(results), 3)

    def test_no_duplicate_entries_on_multi_tag_match(self) -> None:
        """An entry matching on two queried tags should appear only once."""
        self.adapter.write(_make_entry(id="m1", tags=["python", "coding"]))
        results = self.adapter.query(["python", "coding"])
        ids = [e.id for e in results]
        self.assertEqual(ids.count("m1"), 1, "Entry appeared multiple times in results")


class TestWriteAndRetrieve(unittest.TestCase):
    """Write, upsert, and retrieval correctness."""

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.adapter = SQLiteMemoryAdapter(db_path=self._tmp.name)

    def tearDown(self) -> None:
        self.adapter.close()
        Path(self._tmp.name).unlink(missing_ok=True)

    def test_write_and_get_by_id(self) -> None:
        entry = _make_entry(id="m1", tags=["alpha", "beta"])
        result = self.adapter.write(entry)
        self.assertTrue(result.success)

        loaded = self.adapter.get_by_id("m1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.content, "test content")  # type: ignore[union-attr]
        self.assertEqual(set(loaded.relevance_tags), {"alpha", "beta"})  # type: ignore[union-attr]

    def test_upsert_updates_tags(self) -> None:
        """Writing the same ID with different tags replaces the old tags."""
        self.adapter.write(_make_entry(id="m1", tags=["old_tag"]))
        self.adapter.write(_make_entry(id="m1", tags=["new_tag"]))

        loaded = self.adapter.get_by_id("m1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.relevance_tags, ["new_tag"])  # type: ignore[union-attr]

        # "old_tag" should no longer match.
        results = self.adapter.query(["old_tag"])
        self.assertEqual(len(results), 0)

    def test_get_nonexistent_returns_none(self) -> None:
        self.assertIsNone(self.adapter.get_by_id("nonexistent"))

    def test_deprecate(self) -> None:
        self.adapter.write(_make_entry(id="m1", tags=["test"]))
        self.assertTrue(self.adapter.deprecate("m1"))

        # Should not appear in default query.
        results = self.adapter.query(["test"])
        self.assertEqual(len(results), 0)

    def test_deprecate_nonexistent_returns_false(self) -> None:
        self.assertFalse(self.adapter.deprecate("nonexistent"))

    def test_is_available(self) -> None:
        self.assertTrue(self.adapter.is_available())

    def test_tags_are_normalised_lowercase(self) -> None:
        """Tags written as 'Python' should be stored as 'python'."""
        self.adapter.write(_make_entry(id="m1", tags=["Python", "AI"]))
        loaded = self.adapter.get_by_id("m1")
        self.assertIsNotNone(loaded)
        self.assertEqual(set(loaded.relevance_tags), {"python", "ai"})  # type: ignore[union-attr]

    def test_empty_tags_handled(self) -> None:
        """An entry with no tags should write and retrieve cleanly."""
        self.adapter.write(_make_entry(id="m1", tags=[]))
        loaded = self.adapter.get_by_id("m1")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.relevance_tags, [])  # type: ignore[union-attr]

    def test_tag_reuse_across_entries(self) -> None:
        """Multiple entries sharing a tag should reuse the same tags row."""
        self.adapter.write(_make_entry(id="m1", tags=["shared"]))
        self.adapter.write(_make_entry(id="m2", tags=["shared"]))

        tag_rows = self.adapter._conn.execute(
            "SELECT COUNT(*) FROM tags WHERE name = 'shared'"
        ).fetchone()
        self.assertEqual(tag_rows[0], 1, "Tag 'shared' should have exactly one row")


class TestLegacyMigration(unittest.TestCase):
    """Test migration from legacy TEXT-column schema to normalised tables."""

    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self._db_path = self._tmp.name
        self._adapter: SQLiteMemoryAdapter | None = None

    def tearDown(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
        Path(self._db_path).unlink(missing_ok=True)

    def test_migration_from_legacy_schema(self) -> None:
        """Create a DB with the old schema, then open with new adapter."""
        # Step 1: Create legacy database with TEXT column.
        conn = sqlite3.connect(self._db_path)
        conn.execute("""
            CREATE TABLE memories (
                id            TEXT PRIMARY KEY,
                content       TEXT NOT NULL,
                source        TEXT NOT NULL,
                created_at    TEXT NOT NULL,
                last_accessed TEXT NOT NULL,
                access_count  INTEGER DEFAULT 0,
                relevance_tags TEXT DEFAULT '[]',
                embedding     TEXT,
                trust_level   REAL DEFAULT 0.5,
                deprecated    INTEGER DEFAULT 0
            )
        """)
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """INSERT INTO memories
               (id, content, source, created_at, last_accessed, relevance_tags)
               VALUES (?, ?, ?, ?, ?, ?)""",
            ("legacy-1", "old memory", "owner", now, now, json.dumps(["python", "ai"])),
        )
        conn.execute(
            """INSERT INTO memories
               (id, content, source, created_at, last_accessed, relevance_tags)
               VALUES (?, ?, ?, ?, ?, ?)""",
            ("legacy-2", "another memory", "inferred", now, now, json.dumps(["music"])),
        )
        conn.commit()
        conn.close()

        # Step 2: Open with new adapter (should trigger migration).
        self._adapter = SQLiteMemoryAdapter(db_path=self._db_path)

        # Step 3: Verify migration.
        # Legacy column should be gone.
        columns = {
            row[1]
            for row in self._adapter._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        self.assertNotIn("relevance_tags", columns)

        # Tags should be in normalised tables.
        entry1 = self._adapter.get_by_id("legacy-1")
        self.assertIsNotNone(entry1)
        self.assertEqual(set(entry1.relevance_tags), {"python", "ai"})  # type: ignore[union-attr]

        entry2 = self._adapter.get_by_id("legacy-2")
        self.assertIsNotNone(entry2)
        self.assertEqual(entry2.relevance_tags, ["music"])  # type: ignore[union-attr]

        # Queries should work via JOIN.
        results = self._adapter.query(["python"])
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].id, "legacy-1")


if __name__ == "__main__":
    unittest.main()

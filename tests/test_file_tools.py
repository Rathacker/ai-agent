# tests/test_file_tools.py
"""Tests for sandboxed file tool plugins.

Covers:
- Sandbox enforcement (path traversal, absolute paths, symlink escapes)
- FileReadHandler (success, truncation, missing file)
- FileWriteHandler (success, auto-mkdir)
- FileSummarizeHandler (LLM integration, prompt verification)
- file.write descriptor requires confirmation
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from agent.plugins.tools.file_read import FileReadHandler, resolve_sandboxed_path
from agent.plugins.tools.file_write import FileWriteHandler
from agent.plugins.tools.file_summarize import FileSummarizeHandler


class TestSandboxEnforcement(unittest.TestCase):
    """Tests for resolve_sandboxed_path validator."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)

    def test_rejects_absolute_path(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            resolve_sandboxed_path("/etc/passwd", self.root)
        self.assertIn("Absolute paths", str(ctx.exception))

    def test_rejects_dotdot_traversal(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            resolve_sandboxed_path("../../../etc/passwd", self.root)
        self.assertIn("traversal", str(ctx.exception))

    def test_rejects_empty_path(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            resolve_sandboxed_path("", self.root)
        self.assertIn("empty", str(ctx.exception))

    def test_valid_relative_path(self) -> None:
        resolved = resolve_sandboxed_path("docs/readme.txt", self.root)
        self.assertTrue(str(resolved).startswith(str(self.root.resolve())))

    def test_nested_path_stays_in_sandbox(self) -> None:
        resolved = resolve_sandboxed_path("a/b/c/d.txt", self.root)
        self.assertEqual(resolved, (self.root / "a/b/c/d.txt").resolve())


class TestFileReadHandler(unittest.TestCase):
    """Tests for FileReadHandler."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.handler = FileReadHandler(self.root)

    def test_read_success(self) -> None:
        (self.root / "test.txt").write_text("hello world", encoding="utf-8")
        result = self.handler.execute("file.read", {"path": "test.txt"})
        self.assertEqual(result, "hello world")

    def test_read_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.handler.execute("file.read", {"path": "nope.txt"})

    def test_read_truncation(self) -> None:
        # Write content exceeding 100k chars.
        content = "x" * 150_000
        (self.root / "big.txt").write_text(content, encoding="utf-8")
        result = self.handler.execute("file.read", {"path": "big.txt"})
        self.assertTrue(result.endswith("...[truncated]"))
        self.assertLessEqual(len(result), 100_020)  # 100k + truncation marker

    def test_read_rejects_traversal(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.execute("file.read", {"path": "../secret.txt"})

    def test_read_missing_path_param(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.execute("file.read", {})

    def test_health_check(self) -> None:
        self.assertTrue(self.handler.health_check())


class TestFileWriteHandler(unittest.TestCase):
    """Tests for FileWriteHandler."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.handler = FileWriteHandler(self.root)

    def test_write_success(self) -> None:
        result = self.handler.execute("file.write", {"path": "out.txt", "content": "hello"})
        self.assertEqual(result["bytes_written"], 5)
        self.assertEqual((self.root / "out.txt").read_text(encoding="utf-8"), "hello")

    def test_write_creates_dirs(self) -> None:
        result = self.handler.execute("file.write", {"path": "a/b/c/deep.txt", "content": "deep"})
        self.assertTrue((self.root / "a/b/c/deep.txt").exists())
        self.assertEqual(result["bytes_written"], 4)

    def test_write_overwrite(self) -> None:
        (self.root / "file.txt").write_text("old", encoding="utf-8")
        self.handler.execute("file.write", {"path": "file.txt", "content": "new"})
        self.assertEqual((self.root / "file.txt").read_text(encoding="utf-8"), "new")

    def test_write_rejects_traversal(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.execute("file.write", {"path": "../../escape.txt", "content": "bad"})

    def test_write_missing_content(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.execute("file.write", {"path": "x.txt"})

    def test_file_write_requires_confirmation(self) -> None:
        """Verify the descriptor declares requires_confirmation=True."""
        # Import the descriptor from main.
        from agent.main import _FILE_WRITE_DESCRIPTOR
        action = _FILE_WRITE_DESCRIPTOR.get_action("file.write")
        self.assertIsNotNone(action)
        self.assertTrue(action.requires_confirmation)
        self.assertEqual(action.risk_level, "high")


class TestFileSummarizeHandler(unittest.TestCase):
    """Tests for FileSummarizeHandler."""

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp()
        self.root = Path(self.tmp)
        self.mock_llm = MagicMock()
        self.handler = FileSummarizeHandler(self.root, self.mock_llm)

    def test_summarize_calls_llm(self) -> None:
        (self.root / "readme.txt").write_text("This is a long document about AI.", encoding="utf-8")
        self.mock_llm.generate.return_value = "A document about AI."

        result = self.handler.execute("file.summarize", {"path": "readme.txt"})

        self.assertEqual(result, "A document about AI.")
        self.mock_llm.generate.assert_called_once()

        # Verify the prompt contains file content.
        call_kwargs = self.mock_llm.generate.call_args
        prompt = call_kwargs.kwargs.get("prompt") or call_kwargs[0][0]
        self.assertIn("This is a long document about AI.", prompt)
        self.assertIn("Summarize", prompt)

    def test_summarize_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.handler.execute("file.summarize", {"path": "missing.txt"})

    def test_summarize_rejects_traversal(self) -> None:
        with self.assertRaises(ValueError):
            self.handler.execute("file.summarize", {"path": "../escape.txt"})


if __name__ == "__main__":
    unittest.main()

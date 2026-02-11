# tests/test_tool_selector.py
"""Tests for deterministic ToolSelector routing."""
from __future__ import annotations

import unittest

from agent.core.tool_selector import ToolSelector


_ALL_TOOLS = frozenset({"file.read", "file.write", "file.summarize"})


class TestToolSelectorDeterministicRouting(unittest.TestCase):
    """Verify keyword-based routing returns correct tool names."""

    def setUp(self) -> None:
        self.selector = ToolSelector(registered_tools=_ALL_TOOLS)

    # ── file.write routes ──────────────────────────────────────

    def test_write_to_returns_write(self) -> None:
        result = self.selector.select("code_help", "write a haiku about Python to notes.txt")
        self.assertEqual(result, "file.write")

    def test_save_to_returns_write(self) -> None:
        result = self.selector.select("planning", "save to output.txt")
        self.assertEqual(result, "file.write")

    def test_create_file_returns_write(self) -> None:
        result = self.selector.select("general", "create file readme.md with hello")
        self.assertEqual(result, "file.write")

    # ── file.summarize routes ──────────────────────────────────

    def test_summarize_returns_summarize(self) -> None:
        result = self.selector.select("general", "summarize notes.txt")
        self.assertEqual(result, "file.summarize")

    def test_tldr_returns_summarize(self) -> None:
        result = self.selector.select("personal", "tldr of that file")
        self.assertEqual(result, "file.summarize")

    # ── file.read routes ───────────────────────────────────────

    def test_read_the_file_returns_read(self) -> None:
        result = self.selector.select("personal", "read the file notes.txt")
        self.assertEqual(result, "file.read")

    def test_show_me_returns_read(self) -> None:
        result = self.selector.select("code_help", "show me the config file")
        self.assertEqual(result, "file.read")

    def test_contents_of_returns_read(self) -> None:
        result = self.selector.select("code_help", "contents of readme.md")
        self.assertEqual(result, "file.read")

    # ── No match ───────────────────────────────────────────────

    def test_no_match_returns_none(self) -> None:
        result = self.selector.select("greeting", "hello there")
        self.assertIsNone(result)

    def test_unrelated_query_returns_none(self) -> None:
        result = self.selector.select("code_help", "explain recursion")
        self.assertIsNone(result)

    # ── Registration filtering ─────────────────────────────────

    def test_unregistered_tool_not_returned(self) -> None:
        selector = ToolSelector(registered_tools=frozenset({"file.read"}))
        # "write to" would match file.write, but it's not registered.
        result = selector.select("code_help", "write to notes.txt")
        self.assertIsNone(result)

    def test_only_registered_tools_returned(self) -> None:
        selector = ToolSelector(registered_tools=frozenset({"file.read"}))
        result = selector.select("code_help", "read the file config.yaml")
        self.assertEqual(result, "file.read")

    # ── Determinism ────────────────────────────────────────────

    def test_deterministic_same_input_same_output(self) -> None:
        results = {
            self.selector.select("code_help", "write to notes.txt")
            for _ in range(10)
        }
        self.assertEqual(len(results), 1)
        self.assertEqual(results.pop(), "file.write")


if __name__ == "__main__":
    unittest.main()

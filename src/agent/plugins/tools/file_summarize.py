# src/agent/plugins/tools/file_summarize.py
"""File-summarize capability handler — reads + LLM summarization.

Implements CapabilityHandler for the ``file.summarize`` action.
Composes FileReadHandler for sandbox-safe reads, then sends content
to LLMPort.generate() with a summarization prompt.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agent.plugins.tools.file_read import resolve_sandboxed_path
from agent.ports.capability_port import CapabilityHandler
from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)

_SUMMARIZE_PROMPT = (
    "Summarize the following file content concisely.\n"
    "Return plain text summary only.\n\n"
    "---\n{content}\n---"
)


class FileSummarizeHandler(CapabilityHandler):
    """Read a file and return an LLM-generated summary.

    Action: ``file.summarize``
    Input:  ``{"path": "relative/path.txt", "max_tokens": optional int}``
    Output: summary string.
    """

    def __init__(self, root_dir: Path, llm: LLMPort) -> None:
        self._root = root_dir
        self._llm = llm

    def execute(self, action_name: str, params: dict[str, Any]) -> str:
        """Read file, then summarize via LLM."""
        path_str = params.get("path")
        if not path_str or not isinstance(path_str, str):
            raise ValueError("Missing or invalid 'path' parameter.")

        resolved = resolve_sandboxed_path(path_str, self._root)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path_str}")
        if not resolved.is_file():
            raise ValueError(f"Not a regular file: {path_str}")

        # Read content (truncate to keep LLM context manageable).
        content = resolved.read_text(encoding="utf-8")
        max_input_chars = 50_000  # Keep prompt within LLM context limits.
        if len(content) > max_input_chars:
            content = content[:max_input_chars] + "\n...[truncated]"

        max_tokens = params.get("max_tokens", 512)
        if not isinstance(max_tokens, int) or max_tokens < 1:
            max_tokens = 512

        prompt = _SUMMARIZE_PROMPT.format(content=content)
        summary = self._llm.generate(
            prompt=prompt,
            system_prompt="You are a precise document summarizer.",
            temperature=0.0,
            max_tokens=max_tokens,
        )

        logger.info(
            "file.summarize success: '%s' → %d char summary",
            path_str,
            len(summary),
        )
        return summary

    def health_check(self) -> bool:
        return self._root.is_dir() and self._llm.is_available()

# src/agent/plugins/tools/file_read.py
"""File-read capability handler — sandboxed, auditable, truncation-safe.

Implements CapabilityHandler for the ``file.read`` action.
All paths are resolved relative to the configured sandbox root.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agent.ports.capability_port import CapabilityHandler

logger = logging.getLogger(__name__)

# Maximum characters returned before truncation.
_MAX_CHARS = 100_000


def resolve_sandboxed_path(relative_path: str, root_dir: Path) -> Path:
    """Resolve *relative_path* under *root_dir* with sandbox enforcement.

    Raises:
        ValueError: on absolute paths, ``..`` traversal, or symlink escape.
    """
    if not relative_path:
        raise ValueError("Path must not be empty.")

    raw = Path(relative_path)

    # Reject absolute paths (including Unix-style on Windows).
    if raw.is_absolute() or relative_path.startswith("/") or relative_path.startswith("\\"):
        raise ValueError(f"Absolute paths are not allowed: {relative_path}")

    # Reject explicit traversal components.
    if ".." in raw.parts:
        raise ValueError(f"Path traversal ('..') is not allowed: {relative_path}")

    # Resolve and verify containment.
    resolved = (root_dir / raw).resolve()
    root_resolved = root_dir.resolve()

    if not str(resolved).startswith(str(root_resolved)):
        raise ValueError(
            f"Path escapes sandbox: {relative_path} "
            f"resolves to {resolved} (root: {root_resolved})"
        )

    return resolved


class FileReadHandler(CapabilityHandler):
    """Read a file from the sandboxed workspace.

    Action: ``file.read``
    Input:  ``{"path": "relative/path.txt"}``
    Output: file content (str), truncated at 100k chars.
    """

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir

    def execute(self, action_name: str, params: dict[str, Any]) -> str:
        """Read file content with sandbox enforcement."""
        path_str = params.get("path")
        if not path_str or not isinstance(path_str, str):
            raise ValueError("Missing or invalid 'path' parameter.")

        resolved = resolve_sandboxed_path(path_str, self._root)

        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {path_str}")
        if not resolved.is_file():
            raise ValueError(f"Not a regular file: {path_str}")

        content = resolved.read_text(encoding="utf-8")

        if len(content) > _MAX_CHARS:
            content = content[:_MAX_CHARS] + "\n...[truncated]"
            logger.info(
                "file.read truncated output for '%s' at %d chars.",
                path_str,
                _MAX_CHARS,
            )

        logger.info("file.read success: '%s' (%d chars)", path_str, len(content))
        return content

    def health_check(self) -> bool:
        return self._root.is_dir()

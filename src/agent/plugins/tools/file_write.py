# src/agent/plugins/tools/file_write.py
"""File-write capability handler — sandboxed, auto-mkdir, auditable.

Implements CapabilityHandler for the ``file.write`` action.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agent.plugins.tools.file_read import resolve_sandboxed_path
from agent.ports.capability_port import CapabilityHandler

logger = logging.getLogger(__name__)


class FileWriteHandler(CapabilityHandler):
    """Write content to a file in the sandboxed workspace.

    Action: ``file.write``
    Input:  ``{"path": "relative/path.txt", "content": "..."}``
    Output: ``{"bytes_written": int, "path": str}``
    """

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir

    def execute(self, action_name: str, params: dict[str, Any]) -> dict[str, Any]:
        """Write file content with sandbox enforcement."""
        path_str = params.get("path")
        if not path_str or not isinstance(path_str, str):
            raise ValueError("Missing or invalid 'path' parameter.")

        content = params.get("content")
        if content is None or not isinstance(content, str):
            raise ValueError("Missing or invalid 'content' parameter.")

        resolved = resolve_sandboxed_path(path_str, self._root)

        # Auto-create parent directories.
        resolved.parent.mkdir(parents=True, exist_ok=True)

        encoded = content.encode("utf-8")
        resolved.write_bytes(encoded)

        logger.info("file.write success: '%s' (%d bytes)", path_str, len(encoded))
        return {"bytes_written": len(encoded), "path": path_str}

    def health_check(self) -> bool:
        return self._root.is_dir()

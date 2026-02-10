# src/agent/plugins/examples/note_taker.py
"""Example plugin: note_taker — demonstrates manifest and action pattern.

This plugin registers a single action ``take_note`` that returns
a structured note acknowledgement.
"""
from __future__ import annotations

from typing import Any

from agent.plugins.registry import PluginManifest, PluginPermissions


def manifest() -> PluginManifest:
    """Return the plugin manifest — called by the registry at discovery."""
    return PluginManifest(
        name="note_taker",
        version="0.1.0",
        description="Simple note-taking plugin for testing the plugin system.",
        actions=["take_note"],
        permissions=PluginPermissions(
            network=False,
            filesystem=[],
            max_memory_mb=64,
            max_runtime_s=10,
        ),
    )


def take_note(params: dict[str, Any]) -> dict[str, Any]:
    """Take a note from the owner.

    Expects ``params["content"]`` to contain the note text.
    """
    content = params.get("content", "")
    return {
        "action": "take_note",
        "status": "noted",
        "content": content,
        "message": f"Note recorded: '{content[:100]}'",
    }

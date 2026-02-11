# src/agent/core/tool_selector.py
"""ToolSelector — maps intent + context to tool capability names.

Deterministic keyword routing (Phase 1).  Future-ready for LLM-based
tool selection behind a feature flag.

The planner asks the ToolSelector for tool resolution instead of
hardcoding tool names.  If no tool matches, returns None and the
planner uses its existing flow.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# ── Deterministic routing table ────────────────────────────────
#
# Each entry: (intent_pattern, keywords_any, tool_capability_name)
#   intent_pattern = "*" means match ANY intent.
#   keywords_any   = if ANY keyword is found in the user text, route.
#   tool_capability_name = the capability to dispatch.
#
# Order matters — first match wins.  Put more specific entries first.

_ROUTING_TABLE: list[tuple[str, list[str], str]] = [
    # Write/create/save → file.write (ANY intent)
    ("*", ["write to", "save to", "create file", "write file", "output to",
           "write a", "save a", "write the"],                                "file.write"),
    # Summarize → file.summarize (ANY intent)
    ("*", ["summarize", "summary", "tldr", "summarise"],                      "file.summarize"),
    # Read/open/show → file.read (ANY intent)
    ("*", ["read file", "read the file", "open file", "show file", "cat ",
           "view file", "show me", "contents of", "what's in",
           "read the", "read a"],                                             "file.read"),
]


class ToolSelector:
    """Map (intent, text) → tool capability name.

    Deterministic unless LLM routing is enabled (future).
    Only returns capability names from the registered set.
    """

    def __init__(
        self,
        registered_tools: frozenset[str] | None = None,
    ) -> None:
        self._registered = registered_tools or frozenset()

    def select(
        self,
        intent: str,
        text: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> str | None:
        """Return the best tool capability name, or None if no match.

        Args:
            intent: Classified intent label (e.g. 'code_help').
            text:   Raw user input text.
            context: Optional additional context (unused in Phase 1).

        Returns:
            Tool capability name (e.g. 'file.read') or None.
        """
        text_lower = text.lower()

        for route_intent, keywords, tool_name in _ROUTING_TABLE:
            # "*" matches any intent; otherwise require exact match.
            if route_intent != "*" and intent != route_intent:
                continue
            if any(kw in text_lower for kw in keywords):
                # Only return if the tool is actually registered.
                if tool_name in self._registered:
                    logger.debug(
                        "ToolSelector: intent=%s text='%s' → %s",
                        intent,
                        text[:80],
                        tool_name,
                    )
                    return tool_name
                logger.debug(
                    "ToolSelector: matched %s but not registered.", tool_name,
                )

        return None


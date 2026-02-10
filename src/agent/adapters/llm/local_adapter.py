# src/agent/adapters/llm/local_adapter.py
"""Local LLM adapter — stub for llama.cpp / Ollama backends.

Phase 1: echo adapter that returns deterministic output for testing.
Phase 2: implement actual local LLM integration.
"""
from __future__ import annotations

import logging

from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)


class LocalLLMAdapter(LLMPort):
    """Stub/echo LLM adapter for local-first development.

    Returns a deterministic echo of the prompt for testing
    and development without an external LLM dependency.
    """

    def __init__(self, prefix: str = "[LocalLLM] ") -> None:
        self._prefix = prefix

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        # Phase 1: deterministic echo for testing.
        response = f"{self._prefix}Processed: {prompt[:200]}"
        logger.debug("Local LLM echo: %d chars.", len(response))
        return response

    def is_available(self) -> bool:
        return True

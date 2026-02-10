# src/agent/ports/llm_port.py
"""LLMPort — abstraction over any LLM provider.

The core never imports a provider SDK directly; it calls this interface.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class LLMPort(ABC):
    """Abstract interface for language-model interaction.

    Implementations live in ``adapters/llm/``.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Generate a completion from the LLM.

        Returns the raw text output.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM backend is reachable."""

# src/agent/adapters/llm/openai_adapter.py
"""OpenAI LLM adapter — implements LLMPort via the OpenAI SDK.

Import guard: this module is only loaded when the ``openai`` package
is installed (optional dependency).
"""
from __future__ import annotations

import logging
from typing import Any

from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)


class OpenAIAdapter(LLMPort):
    """LLMPort implementation backed by the OpenAI API."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        **client_kwargs: Any,
    ) -> None:
        try:
            import openai  # noqa: F811 — guarded import
        except ImportError as exc:
            raise ImportError(
                "openai package not installed. "
                "Install with: pip install openai"
            ) from exc

        self._client = openai.OpenAI(api_key=api_key, **client_kwargs)
        self._model = model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
        )
        content = response.choices[0].message.content or ""
        logger.debug("OpenAI response: %d chars.", len(content))
        return content

    def is_available(self) -> bool:
        try:
            self._client.models.list()
            return True
        except Exception:
            return False

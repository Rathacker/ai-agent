# src/agent/adapters/llm/ollama_adapter.py
"""Ollama LLM adapter — local-first, deterministic, stdlib-only HTTP.

Connects to a locally running Ollama server via ``urllib.request``.
No external dependencies beyond the Python standard library.

Usage:
    adapter = OllamaAdapter(model="llama3.1")
    if adapter.is_available():
        result = adapter.generate("What is 2+2?")
"""
from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from typing import Any

from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)

_DEFAULT_TIMEOUT_S = 120  # Ollama can be slow on first load.


class OllamaAdapter(LLMPort):
    """LLMPort implementation backed by a local Ollama server.

    Determinism: temperature is forced to 0.0 by default.
    Resilience: never crashes the core — returns empty string on failure.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.1",
        timeout_s: int = _DEFAULT_TIMEOUT_S,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout_s

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        stop: list[str] | None = None,
    ) -> str:
        """Generate a completion via Ollama's /api/generate endpoint."""
        body: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        if system_prompt:
            body["system"] = system_prompt
        if stop:
            body["options"]["stop"] = stop

        try:
            data = json.dumps(body).encode("utf-8")
            req = urllib.request.Request(
                f"{self._base_url}/api/generate",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                response_text = result.get("response", "")
                logger.debug(
                    "Ollama generate: model=%s, prompt_len=%d, response_len=%d",
                    self._model,
                    len(prompt),
                    len(response_text),
                )
                return response_text

        except urllib.error.URLError as exc:
            logger.warning(
                "Ollama connection failed (%s): %s",
                self._base_url,
                exc.reason if hasattr(exc, "reason") else exc,
            )
            return ""
        except TimeoutError:
            logger.warning("Ollama request timed out after %ds.", self._timeout)
            return ""
        except (json.JSONDecodeError, KeyError, OSError) as exc:
            logger.warning("Ollama response error: %s", exc)
            return ""

    def is_available(self) -> bool:
        """Check if Ollama server is reachable by hitting /api/tags."""
        try:
            req = urllib.request.Request(
                f"{self._base_url}/api/tags",
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

# tests/test_ollama_adapter.py
"""Tests for OllamaAdapter — all without requiring a running Ollama server.

Uses unittest.mock to simulate HTTP responses and failures.
"""
from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import URLError

from agent.adapters.llm.ollama_adapter import OllamaAdapter


class TestOllamaAdapterUnavailable(unittest.TestCase):
    """Tests for graceful failure when Ollama is not running."""

    def test_is_available_returns_false(self) -> None:
        """is_available should return False when server is down."""
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen") as mock_open:
            mock_open.side_effect = URLError("Connection refused")
            adapter = OllamaAdapter()
            self.assertFalse(adapter.is_available())

    def test_generate_returns_empty_on_connection_refused(self) -> None:
        """generate should return empty string, not crash."""
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen") as mock_open:
            mock_open.side_effect = URLError("Connection refused")
            adapter = OllamaAdapter()
            result = adapter.generate("Hello")
            self.assertEqual(result, "")

    def test_generate_returns_empty_on_timeout(self) -> None:
        """generate should return empty string on timeout."""
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen") as mock_open:
            mock_open.side_effect = TimeoutError("timed out")
            adapter = OllamaAdapter()
            result = adapter.generate("Hello")
            self.assertEqual(result, "")


class TestOllamaAdapterSuccess(unittest.TestCase):
    """Tests for successful Ollama interaction (mocked)."""

    def _mock_response(self, body: dict) -> MagicMock:
        """Create a mock HTTP response."""
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(body).encode("utf-8")
        mock_resp.status = 200
        mock_resp.__enter__ = lambda s: s
        mock_resp.__exit__ = MagicMock(return_value=False)
        return mock_resp

    def test_generate_success(self) -> None:
        """Successful generation returns response text."""
        mock_resp = self._mock_response({"response": "42"})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp):
            adapter = OllamaAdapter(model="llama3.1")
            result = adapter.generate("What is the meaning of life?")
            self.assertEqual(result, "42")

    def test_generate_with_system_prompt(self) -> None:
        """System prompt should be included in the request body."""
        mock_resp = self._mock_response({"response": "done"})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp) as mock_open:
            adapter = OllamaAdapter()
            adapter.generate("test", system_prompt="You are a poet.")

            # Check the request body.
            call_args = mock_open.call_args
            req = call_args[0][0]
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["system"], "You are a poet.")

    def test_generate_temperature_zero(self) -> None:
        """Temperature should default to 0.0 for determinism."""
        mock_resp = self._mock_response({"response": "ok"})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp) as mock_open:
            adapter = OllamaAdapter()
            adapter.generate("test")

            call_args = mock_open.call_args
            req = call_args[0][0]
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["options"]["temperature"], 0.0)

    def test_is_available_success(self) -> None:
        """is_available should return True when server responds."""
        mock_resp = self._mock_response({"models": []})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp):
            adapter = OllamaAdapter()
            self.assertTrue(adapter.is_available())

    def test_stream_is_false(self) -> None:
        """Stream should always be False."""
        mock_resp = self._mock_response({"response": "ok"})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp) as mock_open:
            adapter = OllamaAdapter()
            adapter.generate("test")

            call_args = mock_open.call_args
            req = call_args[0][0]
            body = json.loads(req.data.decode("utf-8"))
            self.assertFalse(body["stream"])

    def test_model_name_in_request(self) -> None:
        """Model name should be included in request."""
        mock_resp = self._mock_response({"response": "ok"})
        with patch("agent.adapters.llm.ollama_adapter.urllib.request.urlopen", return_value=mock_resp) as mock_open:
            adapter = OllamaAdapter(model="llama3.1")
            adapter.generate("test")

            call_args = mock_open.call_args
            req = call_args[0][0]
            body = json.loads(req.data.decode("utf-8"))
            self.assertEqual(body["model"], "llama3.1")


if __name__ == "__main__":
    unittest.main()

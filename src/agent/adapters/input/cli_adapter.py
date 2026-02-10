# src/agent/adapters/input/cli_adapter.py
"""CLI input adapter — reads from stdin."""
from __future__ import annotations

from agent.ports.input_port import InputPort, RawInput


class CLIInputAdapter(InputPort):
    """Reads owner input from the command line."""

    def __init__(self, prompt: str = ">>> ") -> None:
        self._prompt = prompt

    def receive(self) -> RawInput:
        text = input(self._prompt)
        return RawInput(text=text, modality="cli")

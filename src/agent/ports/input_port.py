# src/agent/ports/input_port.py
"""InputPort — abstraction over input modality (CLI, API, voice, etc.)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from pydantic import BaseModel, Field


class RawInput(BaseModel):
    """Raw input received from any modality."""

    text: str
    modality: str = Field(default="cli", description="e.g. 'cli', 'api', 'voice'.")
    timestamp: datetime = Field(default_factory=lambda: datetime.now())


class InputPort(ABC):
    """Abstract interface for receiving owner input.

    Implementations live in ``adapters/input/``.
    """

    @abstractmethod
    def receive(self) -> RawInput:
        """Block until input is available, then return it."""

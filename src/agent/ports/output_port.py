# src/agent/ports/output_port.py
"""OutputPort — abstraction over output modality (CLI, API, voice, etc.)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class AgentResponse(BaseModel):
    """Structured response delivered to the owner."""

    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


class OutputPort(ABC):
    """Abstract interface for delivering agent output.

    Implementations live in ``adapters/output/``.
    """

    @abstractmethod
    def deliver(self, response: AgentResponse) -> None:
        """Send the response to the owner."""

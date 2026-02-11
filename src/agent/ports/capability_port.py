# src/agent/ports/capability_port.py
"""Abstract capability handler interface.

Every capability implementation — regardless of modality — must implement
this interface.  Handlers are stateless: no data persists between
invocations, no side channels, no self-scheduling.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CapabilityHandler(ABC):
    """Base interface for all capability implementations.

    Invariants:
    - Stateless across invocations.
    - Never calls other capabilities.
    - Never accesses Policy Engine, Planner, or Executor.
    - Never persists data outside declared outputs.
    """

    @abstractmethod
    def execute(self, action_name: str, params: dict[str, Any]) -> Any:
        """Dispatch a single action.

        Args:
            action_name: Must be in the capability's action catalog.
            params: Validated against the action's input_schema by the
                    registry before reaching here.

        Returns:
            Action output.  Validated against output_schema by the
            registry after return.

        Raises:
            Any exception — classified by the Executor's failure taxonomy.
        """

    @abstractmethod
    def health_check(self) -> bool:
        """Return True if the capability is operational."""

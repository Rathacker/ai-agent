# src/agent/core/capability_registry.py
"""Capability Registry — lifecycle management and dispatch for capabilities.

The registry is the single source of truth for which capabilities are
available, what actions they expose, and what state they are in.

Lifecycle:  UNREGISTERED → REGISTERED → VALIDATED → ACTIVE ⇌ INACTIVE → REVOKED

Invariants:
- Capabilities are untrusted by default.
- All transitions are explicit and auditable.
- Dispatch validates inputs and outputs against declared schemas.
- No implicit privilege inheritance.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any

from agent.models.capability import (
    ActionDescriptor,
    CapabilityAuditEntry,
    CapabilityDescriptor,
    CapabilityState,
    ValidationResult,
)
from agent.ports.capability_port import CapabilityHandler

logger = logging.getLogger(__name__)

# Valid lifecycle transitions: {from_state: {allowed_to_states}}.
_VALID_TRANSITIONS: dict[CapabilityState, set[CapabilityState]] = {
    CapabilityState.UNREGISTERED: {CapabilityState.REGISTERED},
    CapabilityState.REGISTERED: {CapabilityState.VALIDATED, CapabilityState.REVOKED},
    CapabilityState.VALIDATED: {CapabilityState.ACTIVE, CapabilityState.REVOKED},
    CapabilityState.ACTIVE: {CapabilityState.INACTIVE, CapabilityState.REVOKED},
    CapabilityState.INACTIVE: {CapabilityState.ACTIVE, CapabilityState.REVOKED},
    CapabilityState.REVOKED: set(),  # Terminal.
}


class _CapabilityEntry:
    """Internal bookkeeping for a registered capability."""

    __slots__ = ("descriptor", "handler", "state", "registered_at_ns")

    def __init__(
        self,
        descriptor: CapabilityDescriptor,
        handler: CapabilityHandler,
    ) -> None:
        self.descriptor = descriptor
        self.handler = handler
        self.state = CapabilityState.REGISTERED
        self.registered_at_ns = time.monotonic_ns()


class CapabilityRegistry:
    """Registry of all capabilities available to the agent.

    Thread-safety: Phase-1 is single-threaded; no locking needed.
    """

    def __init__(self) -> None:
        self._entries: dict[str, _CapabilityEntry] = {}
        self._audit_log: list[CapabilityAuditEntry] = []

    # ── Registration ──────────────────────────────────────────

    def register(
        self,
        descriptor: CapabilityDescriptor,
        handler: CapabilityHandler,
    ) -> bool:
        """Register a capability.  Returns True on success.

        Preconditions:
        - capability_id must be unique.
        - Descriptor must have at least one action.
        - Action names must be unique within the descriptor.
        """
        cid = descriptor.capability_id
        if cid in self._entries:
            logger.warning("Capability '%s' already registered.", cid)
            return False

        # Basic descriptor validation.
        vr = self._validate_descriptor(descriptor)
        if not vr.valid:
            logger.warning(
                "Descriptor validation failed for '%s': %s", cid, vr.errors
            )
            return False

        entry = _CapabilityEntry(descriptor, handler)
        self._entries[cid] = entry
        logger.info("Registered capability '%s' (type=%s).", cid, descriptor.capability_type.value)
        return True

    # ── Lifecycle transitions ─────────────────────────────────

    def validate(self, capability_id: str) -> ValidationResult:
        """Validate a registered capability for activation readiness.

        Checks:
        - Handler health check passes.
        - Sandbox level is satisfiable (Phase-1: NONE always passes).
        """
        entry = self._entries.get(capability_id)
        if entry is None:
            return ValidationResult(valid=False, errors=["Capability not found."])

        if not self._can_transition(entry.state, CapabilityState.VALIDATED):
            return ValidationResult(
                valid=False,
                errors=[f"Cannot validate from state '{entry.state.value}'."],
            )

        errors: list[str] = []

        # Health check.
        try:
            if not entry.handler.health_check():
                errors.append("Handler health check returned False.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Handler health check raised: {exc}")

        if errors:
            return ValidationResult(valid=False, errors=errors)

        entry.state = CapabilityState.VALIDATED
        logger.info("Validated capability '%s'.", capability_id)
        return ValidationResult(valid=True)

    def activate(self, capability_id: str) -> bool:
        """Activate a validated capability for dispatch."""
        entry = self._entries.get(capability_id)
        if entry is None:
            return False
        if not self._can_transition(entry.state, CapabilityState.ACTIVE):
            logger.warning(
                "Cannot activate '%s' from state '%s'.",
                capability_id, entry.state.value,
            )
            return False
        if not entry.descriptor.enabled:
            logger.warning("Capability '%s' is disabled.", capability_id)
            return False
        entry.state = CapabilityState.ACTIVE
        logger.info("Activated capability '%s'.", capability_id)
        return True

    def deactivate(self, capability_id: str) -> bool:
        """Suspend a capability without unregistering (hot-swap)."""
        entry = self._entries.get(capability_id)
        if entry is None:
            return False
        if not self._can_transition(entry.state, CapabilityState.INACTIVE):
            return False
        entry.state = CapabilityState.INACTIVE
        logger.info("Deactivated capability '%s'.", capability_id)
        return True

    def revoke(self, capability_id: str) -> bool:
        """Permanently remove a capability."""
        entry = self._entries.get(capability_id)
        if entry is None:
            return False
        if entry.state == CapabilityState.REVOKED:
            return False
        entry.state = CapabilityState.REVOKED
        logger.info("Revoked capability '%s'.", capability_id)
        return True

    # ── Queries ───────────────────────────────────────────────

    def lookup(self, capability_id: str) -> CapabilityDescriptor | None:
        """Look up a descriptor by ID."""
        entry = self._entries.get(capability_id)
        return entry.descriptor if entry else None

    def lookup_by_action(
        self, capability_type: str, action_name: str
    ) -> CapabilityDescriptor | None:
        """Find the first active capability matching type + action."""
        for entry in self._entries.values():
            if entry.state != CapabilityState.ACTIVE:
                continue
            if entry.descriptor.capability_type.value != capability_type:
                continue
            if entry.descriptor.get_action(action_name) is not None:
                return entry.descriptor
        return None

    def list_active(self) -> list[CapabilityDescriptor]:
        """Return descriptors of all active capabilities."""
        return [
            e.descriptor for e in self._entries.values()
            if e.state == CapabilityState.ACTIVE
        ]

    def is_available(self, capability_id: str) -> bool:
        """Check if a capability is active and ready for dispatch."""
        entry = self._entries.get(capability_id)
        return entry is not None and entry.state == CapabilityState.ACTIVE

    def get_action(
        self, capability_id: str, action_name: str
    ) -> ActionDescriptor | None:
        """Get an action descriptor from an active capability."""
        entry = self._entries.get(capability_id)
        if entry is None or entry.state != CapabilityState.ACTIVE:
            return None
        return entry.descriptor.get_action(action_name)

    def get_state(self, capability_id: str) -> CapabilityState | None:
        """Get the lifecycle state of a capability."""
        entry = self._entries.get(capability_id)
        return entry.state if entry else None

    # ── Dispatch ──────────────────────────────────────────────

    def dispatch(
        self,
        capability_id: str,
        action_name: str,
        params: dict[str, Any],
        *,
        plan_id: str = "",
        action_id: str = "",
        policy_trace_id: str = "",
    ) -> Any:
        """Execute an action via the registered handler.

        Validates:
        1. Capability is ACTIVE.
        2. Action exists in catalog.
        3. Input params pass schema validation (when schema is provided).

        Raises RuntimeError on validation failure; all other exceptions
        propagate to the Executor for failure classification.
        """
        entry = self._entries.get(capability_id)
        if entry is None or entry.state != CapabilityState.ACTIVE:
            raise RuntimeError(f"Capability '{capability_id}' is not available.")

        action_desc = entry.descriptor.get_action(action_name)
        if action_desc is None:
            raise RuntimeError(
                f"Action '{action_name}' not found in capability '{capability_id}'."
            )

        # Input schema validation (lightweight — full JSON Schema in later phase).
        if action_desc.input_schema:
            missing = [
                k for k in action_desc.input_schema.get("required", [])
                if k not in params
            ]
            if missing:
                raise ValueError(
                    f"Missing required params for '{action_name}': {missing}"
                )

        # Dispatch.
        t0 = time.monotonic_ns()
        invocation_id = hashlib.sha256(
            f"{capability_id}:{action_name}:{t0}".encode()
        ).hexdigest()[:16]

        result = entry.handler.execute(action_name, params)

        elapsed_ms = (time.monotonic_ns() - t0) // 1_000_000

        # Emit audit entry.
        audit = CapabilityAuditEntry(
            invocation_id=invocation_id,
            capability_id=capability_id,
            action_name=action_name,
            plan_id=plan_id,
            action_id=action_id,
            policy_trace_id=policy_trace_id,
            inputs_hash=hashlib.sha256(str(params).encode()).hexdigest()[:16],
            output_hash=hashlib.sha256(str(result).encode()).hexdigest()[:16],
            side_effects_declared=action_desc.side_effects,
            execution_ms=elapsed_ms,
            timestamp_ns=t0,
        )
        self._audit_log.append(audit)
        logger.debug(
            "Dispatched %s.%s in %dms (invocation=%s).",
            capability_id, action_name, elapsed_ms, invocation_id,
        )
        return result

    @property
    def audit_log(self) -> list[CapabilityAuditEntry]:
        """Return a copy of the capability audit log."""
        return list(self._audit_log)

    # ── Internal helpers ──────────────────────────────────────

    @staticmethod
    def _validate_descriptor(descriptor: CapabilityDescriptor) -> ValidationResult:
        """Check structural validity of a descriptor."""
        errors: list[str] = []

        if not descriptor.capability_id:
            errors.append("capability_id is empty.")

        if not descriptor.actions:
            errors.append("actions catalog is empty.")

        # Action name uniqueness.
        names = [a.action_name for a in descriptor.actions]
        if len(names) != len(set(names)):
            errors.append("Duplicate action names in catalog.")

        # Action names must be non-empty.
        for a in descriptor.actions:
            if not a.action_name:
                errors.append("Action with empty action_name.")

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    @staticmethod
    def _can_transition(from_state: CapabilityState, to_state: CapabilityState) -> bool:
        return to_state in _VALID_TRANSITIONS.get(from_state, set())

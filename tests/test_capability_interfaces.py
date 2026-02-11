# tests/test_capability_interfaces.py
"""Comprehensive tests for Stage-9 Capability Interfaces.

Covers:
- Model validation (descriptors, schemas, enums)
- Registry lifecycle (register → validate → activate → deactivate → revoke)
- Handler dispatch with input schema validation
- Lookup by ID and by action
- Hot-plug (deactivate mid-session, re-activate)
- State transition guards
- Duplicate registration rejection
- Descriptor validation (empty catalog, duplicate names)
- Audit trail emission
- Executor integration via registry dispatch
"""
from __future__ import annotations

import pytest
from typing import Any

from agent.core.capability_registry import CapabilityRegistry
from agent.core.executor import Executor
from agent.models.capability import (
    ActionDescriptor,
    CapabilityAuditEntry,
    CapabilityDescriptor,
    CapabilityState,
    CapabilityType,
    FailureModeDescriptor,
    MutationType,
    PermissionScope,
    ProcessScope,
    RateLimit,
    ResourceBounds,
    SandboxLevel,
    SideEffect,
    SideEffectTarget,
    ValidationResult,
)
from agent.models.plan import (
    ActionType,
    ExecutionConfig,
    ExecutionOutcome,
    Plan,
    PlannedAction,
    PlanningMode,
)
from agent.ports.capability_port import CapabilityHandler


# ── Test handler ──────────────────────────────────────────────


class EchoHandler(CapabilityHandler):
    """Simple echo handler for testing."""

    def execute(self, action_name: str, params: dict[str, Any]) -> Any:
        if action_name == "echo":
            return params.get("message", "")
        if action_name == "greet":
            return f"Hello, {params.get('name', 'World')}!"
        if action_name == "fail":
            raise ValueError("Intentional failure")
        return None

    def health_check(self) -> bool:
        return True


class UnhealthyHandler(CapabilityHandler):
    """Handler that fails health check."""

    def execute(self, action_name: str, params: dict[str, Any]) -> Any:
        return None

    def health_check(self) -> bool:
        return False


# ── Helpers ───────────────────────────────────────────────────


def _make_descriptor(
    capability_id: str = "cap.test.v1",
    cap_type: CapabilityType = CapabilityType.MESSAGING,
    actions: list[ActionDescriptor] | None = None,
    **kwargs,
) -> CapabilityDescriptor:
    return CapabilityDescriptor(
        capability_id=capability_id,
        capability_type=cap_type,
        display_name="Test Capability",
        actions=actions if actions is not None else [
            ActionDescriptor(action_name="echo", description="Echo input."),
            ActionDescriptor(action_name="greet", description="Greet user."),
        ],
        owner_approved=True,
        **kwargs,
    )


def _make_registry_with_active(
    capability_id: str = "cap.test.v1",
) -> CapabilityRegistry:
    """Create a registry with one active capability."""
    reg = CapabilityRegistry()
    desc = _make_descriptor(capability_id=capability_id)
    reg.register(desc, EchoHandler())
    reg.validate(capability_id)
    reg.activate(capability_id)
    return reg


# ── Model validation ──────────────────────────────────────────


class TestModels:
    def test_capability_type_values(self):
        assert CapabilityType.IO.value == "io"
        assert CapabilityType.CUSTOM.value == "custom"
        assert len(CapabilityType) == 10

    def test_sandbox_level_values(self):
        assert SandboxLevel.NONE.value == "none"
        assert SandboxLevel.VM.value == "vm"

    def test_side_effect_creation(self):
        se = SideEffect(
            target=SideEffectTarget.FILESYSTEM,
            scope="~/Documents/**",
            mutation_type=MutationType.READ,
            reversible=False,
        )
        assert se.target == SideEffectTarget.FILESYSTEM
        assert se.reversible is False

    def test_rate_limit_validation(self):
        rl = RateLimit(max_invocations=10, window_seconds=60)
        assert rl.burst_allowed == 0

    def test_resource_bounds_defaults(self):
        rb = ResourceBounds()
        assert rb.max_cpu_ms == 5_000
        assert rb.max_concurrent == 1

    def test_permission_scope_defaults(self):
        ps = PermissionScope()
        assert ps.filesystem_paths == []
        assert ps.process_scope == ProcessScope.NONE

    def test_action_descriptor_defaults(self):
        ad = ActionDescriptor(action_name="test")
        assert ad.read_only is False
        assert ad.idempotent is False
        assert ad.risk_level == "low"
        assert ad.max_execution_ms == 10_000

    def test_descriptor_get_action(self):
        desc = _make_descriptor()
        assert desc.get_action("echo") is not None
        assert desc.get_action("nonexistent") is None

    def test_validation_result(self):
        vr = ValidationResult(valid=True)
        assert vr.errors == []

    def test_capability_audit_entry(self):
        entry = CapabilityAuditEntry(
            invocation_id="inv-1",
            capability_id="cap.test.v1",
            action_name="echo",
        )
        assert entry.execution_ms == 0

    def test_failure_mode_descriptor(self):
        fm = FailureModeDescriptor(
            failure_name="timeout",
            failure_class="timeout",
            retryable=True,
        )
        assert fm.expected_frequency == "rare"


# ── Registry lifecycle ────────────────────────────────────────


class TestRegistryLifecycle:
    def test_register_succeeds(self):
        reg = CapabilityRegistry()
        assert reg.register(_make_descriptor(), EchoHandler()) is True
        assert reg.get_state("cap.test.v1") == CapabilityState.REGISTERED

    def test_register_duplicate_rejected(self):
        reg = CapabilityRegistry()
        reg.register(_make_descriptor(), EchoHandler())
        assert reg.register(_make_descriptor(), EchoHandler()) is False

    def test_register_empty_catalog_rejected(self):
        desc = _make_descriptor(actions=[])
        reg = CapabilityRegistry()
        assert reg.register(desc, EchoHandler()) is False

    def test_register_duplicate_action_names_rejected(self):
        desc = _make_descriptor(actions=[
            ActionDescriptor(action_name="dup"),
            ActionDescriptor(action_name="dup"),
        ])
        reg = CapabilityRegistry()
        assert reg.register(desc, EchoHandler()) is False

    def test_validate_succeeds(self):
        reg = CapabilityRegistry()
        reg.register(_make_descriptor(), EchoHandler())
        result = reg.validate("cap.test.v1")
        assert result.valid is True
        assert reg.get_state("cap.test.v1") == CapabilityState.VALIDATED

    def test_validate_unhealthy_fails(self):
        reg = CapabilityRegistry()
        reg.register(_make_descriptor(), UnhealthyHandler())
        result = reg.validate("cap.test.v1")
        assert result.valid is False
        assert "health check" in result.errors[0].lower()

    def test_validate_not_found(self):
        reg = CapabilityRegistry()
        result = reg.validate("nonexistent")
        assert result.valid is False

    def test_activate_succeeds(self):
        reg = CapabilityRegistry()
        reg.register(_make_descriptor(), EchoHandler())
        reg.validate("cap.test.v1")
        assert reg.activate("cap.test.v1") is True
        assert reg.get_state("cap.test.v1") == CapabilityState.ACTIVE

    def test_activate_from_registered_fails(self):
        """Cannot skip validation."""
        reg = CapabilityRegistry()
        reg.register(_make_descriptor(), EchoHandler())
        assert reg.activate("cap.test.v1") is False

    def test_deactivate_succeeds(self):
        reg = _make_registry_with_active()
        assert reg.deactivate("cap.test.v1") is True
        assert reg.get_state("cap.test.v1") == CapabilityState.INACTIVE

    def test_reactivate_succeeds(self):
        reg = _make_registry_with_active()
        reg.deactivate("cap.test.v1")
        assert reg.activate("cap.test.v1") is True
        assert reg.get_state("cap.test.v1") == CapabilityState.ACTIVE

    def test_revoke_from_active(self):
        reg = _make_registry_with_active()
        assert reg.revoke("cap.test.v1") is True
        assert reg.get_state("cap.test.v1") == CapabilityState.REVOKED

    def test_revoke_is_terminal(self):
        reg = _make_registry_with_active()
        reg.revoke("cap.test.v1")
        assert reg.activate("cap.test.v1") is False
        assert reg.revoke("cap.test.v1") is False

    def test_disabled_capability_cannot_activate(self):
        desc = _make_descriptor(enabled=False)
        reg = CapabilityRegistry()
        reg.register(desc, EchoHandler())
        reg.validate("cap.test.v1")
        assert reg.activate("cap.test.v1") is False


# ── Queries ───────────────────────────────────────────────────


class TestRegistryQueries:
    def test_lookup_returns_descriptor(self):
        reg = _make_registry_with_active()
        desc = reg.lookup("cap.test.v1")
        assert desc is not None
        assert desc.capability_id == "cap.test.v1"

    def test_lookup_not_found(self):
        reg = CapabilityRegistry()
        assert reg.lookup("nonexistent") is None

    def test_lookup_by_action(self):
        reg = _make_registry_with_active()
        desc = reg.lookup_by_action("messaging", "echo")
        assert desc is not None
        assert desc.capability_id == "cap.test.v1"

    def test_lookup_by_action_not_found(self):
        reg = _make_registry_with_active()
        assert reg.lookup_by_action("messaging", "nonexistent") is None

    def test_list_active(self):
        reg = _make_registry_with_active()
        active = reg.list_active()
        assert len(active) == 1
        assert active[0].capability_id == "cap.test.v1"

    def test_list_active_excludes_inactive(self):
        reg = _make_registry_with_active()
        reg.deactivate("cap.test.v1")
        assert len(reg.list_active()) == 0

    def test_is_available(self):
        reg = _make_registry_with_active()
        assert reg.is_available("cap.test.v1") is True
        assert reg.is_available("nonexistent") is False

    def test_get_action(self):
        reg = _make_registry_with_active()
        action = reg.get_action("cap.test.v1", "echo")
        assert action is not None
        assert action.action_name == "echo"

    def test_get_action_inactive_returns_none(self):
        reg = _make_registry_with_active()
        reg.deactivate("cap.test.v1")
        assert reg.get_action("cap.test.v1", "echo") is None


# ── Dispatch ──────────────────────────────────────────────────


class TestRegistryDispatch:
    def test_dispatch_echo(self):
        reg = _make_registry_with_active()
        result = reg.dispatch("cap.test.v1", "echo", {"message": "hello"})
        assert result == "hello"

    def test_dispatch_greet(self):
        reg = _make_registry_with_active()
        result = reg.dispatch("cap.test.v1", "greet", {"name": "Alice"})
        assert result == "Hello, Alice!"

    def test_dispatch_inactive_raises(self):
        reg = _make_registry_with_active()
        reg.deactivate("cap.test.v1")
        with pytest.raises(RuntimeError, match="not available"):
            reg.dispatch("cap.test.v1", "echo", {})

    def test_dispatch_unknown_action_raises(self):
        reg = _make_registry_with_active()
        with pytest.raises(RuntimeError, match="not found"):
            reg.dispatch("cap.test.v1", "nonexistent", {})

    def test_dispatch_missing_required_param_raises(self):
        desc = _make_descriptor(actions=[
            ActionDescriptor(
                action_name="strict",
                input_schema={"required": ["name"]},
            ),
        ])
        reg = CapabilityRegistry()
        reg.register(desc, EchoHandler())
        reg.validate("cap.test.v1")
        reg.activate("cap.test.v1")
        with pytest.raises(ValueError, match="Missing required"):
            reg.dispatch("cap.test.v1", "strict", {})

    def test_dispatch_handler_exception_propagates(self):
        desc = _make_descriptor(actions=[
            ActionDescriptor(action_name="fail"),
        ])
        reg = CapabilityRegistry()
        reg.register(desc, EchoHandler())
        reg.validate("cap.test.v1")
        reg.activate("cap.test.v1")
        with pytest.raises(ValueError, match="Intentional"):
            reg.dispatch("cap.test.v1", "fail", {})


# ── Audit trail ───────────────────────────────────────────────


class TestAuditTrail:
    def test_dispatch_emits_audit_entry(self):
        reg = _make_registry_with_active()
        reg.dispatch("cap.test.v1", "echo", {"message": "hi"})
        log = reg.audit_log
        assert len(log) == 1
        entry = log[0]
        assert entry.capability_id == "cap.test.v1"
        assert entry.action_name == "echo"
        assert entry.execution_ms >= 0
        assert len(entry.invocation_id) == 16

    def test_multiple_dispatches_accumulate(self):
        reg = _make_registry_with_active()
        reg.dispatch("cap.test.v1", "echo", {"message": "a"})
        reg.dispatch("cap.test.v1", "greet", {"name": "B"})
        assert len(reg.audit_log) == 2

    def test_audit_log_is_copy(self):
        reg = _make_registry_with_active()
        reg.dispatch("cap.test.v1", "echo", {"message": "x"})
        log1 = reg.audit_log
        log1.clear()
        assert len(reg.audit_log) == 1  # Original unaffected


# ── Executor integration ──────────────────────────────────────


class TestExecutorIntegration:
    def test_executor_dispatches_via_registry(self):
        """When step has capability_id in params, executor routes through registry."""
        reg = _make_registry_with_active()
        step = PlannedAction(
            action_id="s1",
            action_type=ActionType.OUTPUT,
            name="echo",
            parameters={"capability_id": "cap.test.v1", "message": "works"},
            policy_trace_id="pt-1",
        )
        plan = Plan(plan_id="plan-reg", mode=PlanningMode.LINEAR, steps=[step])
        config = ExecutionConfig(session_id="sess-1", cycle_id=1)
        executor = Executor(config=config, registry=reg)
        trace = executor.execute(plan)

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert trace.results[0].output == "works"

    def test_executor_fallback_to_bindings(self):
        """Without capability_id, executor uses legacy CapabilityBindings path."""
        from agent.core.executor import CapabilityBindings
        reg = _make_registry_with_active()
        step = PlannedAction(
            action_id="s1",
            action_type=ActionType.OUTPUT,
            name="clarify",
            parameters={"message": "legacy"},
            policy_trace_id="pt-1",
        )
        plan = Plan(plan_id="plan-legacy", mode=PlanningMode.LINEAR, steps=[step])
        config = ExecutionConfig(session_id="sess-1", cycle_id=1)
        executor = Executor(config=config, bindings=CapabilityBindings(), registry=reg)
        trace = executor.execute(plan)

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert trace.results[0].output == "legacy"

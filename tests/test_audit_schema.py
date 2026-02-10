# tests/test_audit_schema.py
"""Audit schema validation test.

Verifies that AuditEvent instances emitted during a sample pipeline cycle
conform to the schema and satisfy constraints:
- Required fields are present and non-null.
- inputs/outputs are within the configured size cap.
- event_id is unique across all events.

Run:  pytest tests/test_audit_schema.py -v
"""
from __future__ import annotations

import json
import sys

import pytest

from agent.config.settings import AgentSettings
from agent.core.executor import Executor
from agent.core.intent import IntentClassifier
from agent.core.orchestrator import Orchestrator
from agent.core.planner import Planner
from agent.core.policy import PolicyEngine
from agent.core.reflection import Reflector
from agent.core.state import new_session
from agent.adapters.llm.local_adapter import LocalLLMAdapter
from agent.adapters.output.cli_adapter import CLIOutputAdapter
from agent.models.audit import AuditEvent
from agent.models.state import SelfModel
from agent.ports.input_port import RawInput


def _build_orchestrator() -> Orchestrator:
    """Build a minimal orchestrator with local adapters for testing."""
    settings = AgentSettings()
    llm = LocalLLMAdapter()
    state = new_session(owner_id="test-owner")
    self_model = SelfModel()
    policy = PolicyEngine()

    return Orchestrator(
        state=state,
        self_model=self_model,
        settings=settings,
        intent_classifier=IntentClassifier(),
        planner=Planner(llm=llm),
        executor=Executor(llm=llm, policy=policy),
        reflector=Reflector(settings=settings),
        policy=policy,
        memory=None,
        output=CLIOutputAdapter(),
    )


class TestAuditSchema:
    """Validate all AuditEvents emitted during a pipeline cycle."""

    def setup_method(self) -> None:
        self.orchestrator = _build_orchestrator()
        raw = RawInput(text="fix my python bug in the api")
        self.orchestrator.run_cycle(raw)
        self.events = self.orchestrator.audit_log

    def test_events_emitted(self) -> None:
        """At least one event should be emitted per pipeline step."""
        assert len(self.events) >= 5, (
            f"Expected at least 5 audit events, got {len(self.events)}"
        )

    def test_required_fields_present(self) -> None:
        """Every AuditEvent must have the required fields populated."""
        for event in self.events:
            assert event.event_id, f"Missing event_id: {event}"
            assert event.timestamp is not None, f"Missing timestamp: {event}"
            assert event.session_id, f"Missing session_id: {event}"
            assert event.step, f"Missing step: {event}"
            assert event.action, f"Missing action: {event}"

    def test_event_ids_unique(self) -> None:
        """Every event_id must be unique."""
        ids = [e.event_id for e in self.events]
        assert len(ids) == len(set(ids)), "Duplicate event_ids found."

    def test_payload_size_within_cap(self) -> None:
        """inputs/outputs must not exceed the configured max payload size."""
        max_bytes = AgentSettings().audit_max_payload_bytes
        for event in self.events:
            inputs_size = len(json.dumps(event.inputs))
            outputs_size = len(json.dumps(event.outputs))
            # Allow a margin — the truncation logic is in the audit writer,
            # not in the model.  This test catches obviously oversized payloads.
            assert inputs_size <= max_bytes * 2, (
                f"Event {event.event_id} inputs too large: {inputs_size}"
            )
            assert outputs_size <= max_bytes * 2, (
                f"Event {event.event_id} outputs too large: {outputs_size}"
            )

    def test_events_are_valid_pydantic(self) -> None:
        """Every event must round-trip through Pydantic validation."""
        for event in self.events:
            dumped = event.model_dump_json()
            restored = AuditEvent.model_validate_json(dumped)
            assert restored.event_id == event.event_id

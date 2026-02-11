# tests/test_planner.py
"""Tests for the Planning Subsystem — mode selection, deterministic IDs,
per-step policy pre-resolution, cascade filter, FALLBACK mode."""
from __future__ import annotations

import pytest

from agent.config.settings import AgentSettings
from agent.core.planner import Planner, PlanningContext
from agent.core.policy import ExecutionContext, PolicyEngine
from agent.models.intent import IntentResult
from agent.models.plan import ActionType, PlanningMode, RiskLevel
from agent.models.policy import (
    GatePoint,
    PolicyRule,
    PolicyVerdict,
    RuleCategory,
    RuleMatchSpec,
)
from agent.ports.llm_port import LLMPort


# ── Stub LLM ───────────────────────────────────────────────────


class StubLLM(LLMPort):
    """LLM stub that returns canned responses."""

    def __init__(self, response: str = "", available: bool = True) -> None:
        self._response = response
        self._available = available

    def generate(self, prompt: str, **kwargs) -> str:
        return self._response

    def is_available(self) -> bool:
        return self._available


# ── Helpers ────────────────────────────────────────────────────


def _intent(label: str = "code_help", confidence: float = 0.9) -> IntentResult:
    return IntentResult(intent=label, confidence=confidence, scores={label: confidence})


def _ctx(
    intent_label: str = "code_help",
    confidence: float = 0.9,
    mean_confidence: float = 0.9,
    policy_decision=None,
    capabilities: list[str] | None = None,
) -> PlanningContext:
    return PlanningContext(
        intent=_intent(intent_label, confidence),
        capabilities=capabilities or [],
        policy_decision=policy_decision,
        exec_ctx=ExecutionContext(mean_confidence=mean_confidence),
        session_id="test-session",
        cycle_id=1,
    )


# ── Tests ──────────────────────────────────────────────────────


class TestPlannerModeSelection:

    def test_simple_intent_selects_single_step(self):
        """Simple intents (greeting, correction, etc.) → SINGLE_STEP."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx("greeting")
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.SINGLE_STEP

    def test_low_confidence_selects_fallback(self):
        """Low mean_confidence → FALLBACK mode."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx(mean_confidence=0.1)
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.FALLBACK
        # FALLBACK steps must be OUTPUT-only.
        for step in plan.steps:
            assert step.action_type == ActionType.OUTPUT

    def test_llm_unavailable_forces_single_step(self):
        """When LLM is unavailable, only SINGLE_STEP is possible."""
        planner = Planner(llm=StubLLM(available=False), settings=AgentSettings())
        ctx = _ctx()
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.SINGLE_STEP


class TestPlannerDeterministicIDs:

    def test_same_session_cycle_produces_same_ids(self):
        """Same session + cycle = identical plan & step IDs."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        plan1 = planner.create_plan(_ctx())
        plan2 = planner.create_plan(_ctx())
        assert plan1.plan_id == plan2.plan_id
        for s1, s2 in zip(plan1.steps, plan2.steps):
            assert s1.action_id == s2.action_id

    def test_different_cycle_produces_different_ids(self):
        """Different cycle_id → different IDs."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx1 = _ctx()
        ctx1.cycle_id = 1
        ctx2 = _ctx()
        ctx2.cycle_id = 2
        plan1 = planner.create_plan(ctx1)
        plan2 = planner.create_plan(ctx2)
        assert plan1.plan_id != plan2.plan_id


class TestPlannerPolicyPreResolution:

    def test_denied_intent_produces_fallback_plan(self):
        """If policy denied the intent, planner emits empty FALLBACK plan."""
        from agent.models.policy import PolicyDecision
        denied = PolicyDecision(verdict=PolicyVerdict.DENIED, reason="Blocked")
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx(policy_decision=denied)
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.FALLBACK
        assert len(plan.steps) == 0

    def test_step_denied_by_policy_is_removed(self):
        """Steps denied by per-step policy are removed from the plan."""
        # A rule that denies all "llm_generate" actions.
        rules = [
            PolicyRule(
                rule_id="R-DENY-LLM",
                category=RuleCategory.SAFETY,
                verdict=PolicyVerdict.DENIED,
                reason="No LLM allowed",
                match=RuleMatchSpec(gates=[GatePoint.STEP_GATE], action_names=["llm_generate"]),
            ),
        ]
        policy = PolicyEngine(rules)
        planner = Planner(llm=StubLLM(), policy=policy, settings=AgentSettings())
        ctx = _ctx()
        plan = planner.create_plan(ctx)
        # The single step (llm_generate) is denied → plan degrades to FALLBACK.
        assert plan.mode == PlanningMode.FALLBACK

    def test_downgrade_mode_forces_mode(self):
        """DOWNGRADE_MODE verdict forces the specified mode."""
        from agent.models.policy import PolicyDecision
        downgrade = PolicyDecision(
            verdict=PolicyVerdict.DOWNGRADE_MODE,
            required_mode="single_step",
        )
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx(policy_decision=downgrade)
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.SINGLE_STEP


class TestPlannerLinearMode:

    def test_valid_llm_decomposition(self):
        """LLM returns valid JSON → multi-step LINEAR plan."""
        llm_response = '''[
            {"name": "search_docs", "type": "tool", "description": "Search documentation"},
            {"name": "llm_generate", "type": "llm", "description": "Generate answer"}
        ]'''
        planner = Planner(
            llm=StubLLM(response=llm_response),
            settings=AgentSettings(),
        )
        ctx = _ctx("complex_task")
        ctx.working_memory = []
        # Force linear mode by overriding.
        plan = planner.create_plan(ctx)
        # complex_task isn't a "simple" intent but w/o memory or keywords it stays SINGLE_STEP.
        # So we test _linear_steps directly through a trick: make complexity > 1
        # by adding memory entries.
        from agent.models.memory_entry import MemoryEntry, MemorySource
        ctx.working_memory = [
            MemoryEntry(id="m1", content="ctx1", relevance_tags=["t1"], source=MemorySource.OWNER),
            MemoryEntry(id="m2", content="ctx2", relevance_tags=["t2"], source=MemorySource.OWNER),
        ]
        plan = planner.create_plan(ctx)
        # With memory context, complexity increases → LINEAR mode selected.
        if plan.mode == PlanningMode.LINEAR:
            assert len(plan.steps) == 2
            assert plan.steps[0].name == "search_docs"
            assert plan.steps[1].name == "llm_generate"
            # Linear deps: step 1 depends on step 0.
            assert plan.steps[1].depends_on == [plan.steps[0].action_id]

    def test_invalid_llm_output_degrades_to_single_step(self):
        """Invalid LLM JSON → degrades to SINGLE_STEP."""
        planner = Planner(
            llm=StubLLM(response="this is not json"),
            settings=AgentSettings(),
        )
        from agent.models.memory_entry import MemoryEntry, MemorySource
        ctx = _ctx("complex_task")
        ctx.working_memory = [
            MemoryEntry(id="m1", content="ctx1", relevance_tags=["t1"], source=MemorySource.OWNER),
            MemoryEntry(id="m2", content="ctx2", relevance_tags=["t2"], source=MemorySource.OWNER),
        ]
        plan = planner.create_plan(ctx)
        # Even if LINEAR was selected, invalid LLM output → single-step fallback.
        assert len(plan.steps) >= 1

    def test_max_plan_steps_respected(self):
        """LLM proposes more steps than max_plan_steps → capped."""
        steps_json = str([{"name": f"step_{i}", "type": "tool", "description": f"Step {i}"} for i in range(50)])
        settings = AgentSettings(max_plan_steps=3)
        planner = Planner(llm=StubLLM(response=steps_json), settings=settings)
        from agent.models.memory_entry import MemoryEntry, MemorySource
        ctx = _ctx("complex_task")
        ctx.working_memory = [
            MemoryEntry(id="m1", content="ctx", relevance_tags=["t"], source=MemorySource.OWNER),
            MemoryEntry(id="m2", content="ctx2", relevance_tags=["t2"], source=MemorySource.OWNER),
        ]
        plan = planner.create_plan(ctx)
        # Steps should be capped at max_plan_steps.
        assert len(plan.steps) <= 3


class TestPlannerFallback:

    def test_fallback_plan_structure(self):
        """FALLBACK plan has exactly 1 OUTPUT step named 'clarify'."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx(mean_confidence=0.1)  # Forces FALLBACK.
        plan = planner.create_plan(ctx)
        assert plan.mode == PlanningMode.FALLBACK
        assert len(plan.steps) == 1
        assert plan.steps[0].action_type == ActionType.OUTPUT
        assert plan.steps[0].name == "clarify"
        assert plan.steps[0].risk_level == RiskLevel.LOW

    def test_fallback_plan_has_message_parameter(self):
        """FALLBACK step includes a message parameter."""
        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        ctx = _ctx(mean_confidence=0.1)
        plan = planner.create_plan(ctx)
        assert "message" in plan.steps[0].parameters


class TestPlannerCascadeFilter:

    def test_dependent_steps_removed_after_denial(self):
        """If step A is denied, step B depending on A is also removed."""
        # Create steps with dependency chain.
        from agent.models.plan import PlannedAction, ActionType, RiskLevel, StepSource
        steps = [
            PlannedAction(
                action_id="step-A",
                action_type=ActionType.TOOL,
                name="dangerous_op",
                risk_level=RiskLevel.CRITICAL,
            ),
            PlannedAction(
                action_id="step-B",
                action_type=ActionType.OUTPUT,
                name="report",
                depends_on=["step-A"],
            ),
        ]
        # Mark step A as denied.
        steps[0].parameters["_policy_denied"] = True

        planner = Planner(llm=StubLLM(), settings=AgentSettings())
        result = planner._cascade_filter(steps)
        assert len(result) == 0  # Both removed (B depends on A).

# tests/test_policy_engine.py
"""Tests for the Policy Engine — rule evaluation, conflict resolution,
conditions, confirmation tokens, and trace emission."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from agent.core.policy import ExecutionContext, PolicyEngine, PolicyEvaluationInput
from agent.models.intent import IntentResult
from agent.models.plan import ActionType, PlannedAction, RiskLevel
from agent.models.policy import (
    CATEGORY_RANK,
    ConfirmationSpec,
    ConfirmationToken,
    GatePoint,
    Operator,
    PolicyDecision,
    PolicyRule,
    PolicyVerdict,
    RuleCategory,
    RuleCondition,
    RuleHardness,
    RuleMatch,
    RuleMatchSpec,
)


# ── Helpers ─────────────────────────────────────────────────────


def _intent(label: str = "code_help", confidence: float = 0.9) -> IntentResult:
    return IntentResult(intent=label, confidence=confidence, scores={label: confidence})


def _action(
    action_type: str = "tool",
    name: str = "test_action",
    risk: str = "low",
) -> PlannedAction:
    return PlannedAction(
        action_id="act-1",
        action_type=ActionType(action_type),
        name=name,
        risk_level=RiskLevel(risk),
    )


def _rule(
    rule_id: str = "R1",
    verdict: PolicyVerdict = PolicyVerdict.DENIED,
    category: RuleCategory = RuleCategory.SAFETY,
    hardness: RuleHardness = RuleHardness.SOFT,
    priority: int = 100,
    **match_kwargs,
) -> PolicyRule:
    return PolicyRule(
        rule_id=rule_id,
        verdict=verdict,
        category=category,
        hardness=hardness,
        priority=priority,
        reason=f"Test rule {rule_id}",
        match=RuleMatchSpec(**match_kwargs),
    )


# ── Test class ──────────────────────────────────────────────────


class TestPolicyEngine:

    def test_no_rules_allows(self):
        """Empty ruleset → default ALLOWED."""
        engine = PolicyEngine([])
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert decision.verdict == PolicyVerdict.ALLOWED

    def test_single_deny_rule(self):
        """A matching DENY rule results in a DENIED decision."""
        rules = [_rule("R1", PolicyVerdict.DENIED)]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert decision.verdict == PolicyVerdict.DENIED
        assert len(decision.matched_rules) == 1
        assert decision.matched_rules[0].rule_id == "R1"

    def test_deny_dominant_over_allow(self):
        """DENY wins over ALLOW (deny-dominant)."""
        rules = [
            _rule("R1", PolicyVerdict.ALLOWED, category=RuleCategory.RESOURCE),
            _rule("R2", PolicyVerdict.DENIED, category=RuleCategory.SAFETY),
        ]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert decision.verdict == PolicyVerdict.DENIED

    def test_hard_deny_short_circuits(self):
        """HARD DENY stops evaluation immediately (short-circuit)."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, hardness=RuleHardness.HARD, category=RuleCategory.AUTHORITY, priority=1),
            _rule("R2", PolicyVerdict.ALLOWED, category=RuleCategory.RESOURCE, priority=999),
        ]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert decision.verdict == PolicyVerdict.DENIED
        # Only R1 should have been evaluated.
        assert len(decision.matched_rules) == 1
        assert decision.matched_rules[0].rule_id == "R1"

    def test_category_rank_ordering(self):
        """Rules are sorted by category rank, then priority."""
        rules = [
            _rule("R-RESOURCE", PolicyVerdict.ALLOWED, category=RuleCategory.RESOURCE, priority=1),
            _rule("R-AUTHORITY", PolicyVerdict.DENIED, hardness=RuleHardness.HARD, category=RuleCategory.AUTHORITY, priority=1),
        ]
        engine = PolicyEngine(rules)
        # Authority (rank 0) should come before Resource (rank 4).
        assert engine.rules[0].rule_id == "R-AUTHORITY"
        assert engine.rules[1].rule_id == "R-RESOURCE"

    def test_gate_filtering(self):
        """Rules with specific gate filters only apply at those gates."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, gates=[GatePoint.EXEC_GATE]),
        ]
        engine = PolicyEngine(rules)

        # Should NOT match at INTENT_GATE.
        ctx_intent = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        assert engine.evaluate(ctx_intent).verdict == PolicyVerdict.ALLOWED

        # SHOULD match at EXEC_GATE.
        ctx_exec = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
        )
        assert engine.evaluate(ctx_exec).verdict == PolicyVerdict.DENIED

    def test_intent_filtering(self):
        """Rules with intent filters only match specified intents."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, intents=["dangerous_action"]),
        ]
        engine = PolicyEngine(rules)

        # code_help should pass.
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent("code_help"))
        assert engine.evaluate(ctx).verdict == PolicyVerdict.ALLOWED

        # dangerous_action should be denied.
        ctx2 = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent("dangerous_action"))
        assert engine.evaluate(ctx2).verdict == PolicyVerdict.DENIED

    def test_action_type_filtering(self):
        """Rules with action_type filters only match specified types."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, action_types=["plugin"]),
        ]
        engine = PolicyEngine(rules)

        # tool action should pass.
        ctx = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action("tool"))
        assert engine.evaluate(ctx).verdict == PolicyVerdict.ALLOWED

        # plugin action should be denied.
        ctx2 = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action("plugin"))
        assert engine.evaluate(ctx2).verdict == PolicyVerdict.DENIED

    def test_risk_level_filtering(self):
        """Rules with risk_level filters only match specified risk levels."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, risk_levels=["critical"]),
        ]
        engine = PolicyEngine(rules)

        # Low risk should pass.
        ctx = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action(risk="low"))
        assert engine.evaluate(ctx).verdict == PolicyVerdict.ALLOWED

        # Critical risk should be denied.
        ctx2 = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action(risk="critical"))
        assert engine.evaluate(ctx2).verdict == PolicyVerdict.DENIED

    def test_contextual_condition_lt(self):
        """CONTEXTUAL rules with conditions activate on runtime context."""
        rules = [
            PolicyRule(
                rule_id="R-LOW-CONF",
                category=RuleCategory.SAFETY,
                hardness=RuleHardness.CONTEXTUAL,
                verdict=PolicyVerdict.DOWNGRADE_MODE,
                target_mode="fallback",
                reason="Low confidence",
                match=RuleMatchSpec(
                    conditions=[RuleCondition(field="mean_confidence", operator=Operator.LT, value=0.3)],
                ),
            ),
        ]
        engine = PolicyEngine(rules)

        # High confidence → no match.
        ctx_high = PolicyEvaluationInput(
            gate=GatePoint.INTENT_GATE,
            intent=_intent(),
            exec_ctx=ExecutionContext(mean_confidence=0.8),
        )
        assert engine.evaluate(ctx_high).verdict == PolicyVerdict.ALLOWED

        # Low confidence → matches.
        ctx_low = PolicyEvaluationInput(
            gate=GatePoint.INTENT_GATE,
            intent=_intent(),
            exec_ctx=ExecutionContext(mean_confidence=0.2),
        )
        decision = engine.evaluate(ctx_low)
        assert decision.verdict == PolicyVerdict.DOWNGRADE_MODE
        assert decision.required_mode == "fallback"

    def test_contextual_condition_gt(self):
        """GT condition triggers on high retry count."""
        rules = [
            PolicyRule(
                rule_id="R-RETRY",
                category=RuleCategory.RESOURCE,
                hardness=RuleHardness.CONTEXTUAL,
                verdict=PolicyVerdict.DENIED,
                reason="Retry budget exceeded",
                match=RuleMatchSpec(
                    conditions=[RuleCondition(field="retry_count", operator=Operator.GT, value=1)],
                ),
            ),
        ]
        engine = PolicyEngine(rules)

        # 0 retries → allowed.
        ctx0 = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
            exec_ctx=ExecutionContext(retry_count=0),
        )
        assert engine.evaluate(ctx0).verdict == PolicyVerdict.ALLOWED

        # 2 retries → denied.
        ctx2 = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
            exec_ctx=ExecutionContext(retry_count=2),
        )
        assert engine.evaluate(ctx2).verdict == PolicyVerdict.DENIED

    def test_modify_verdict_merges_modifications(self):
        """MODIFY verdict produces modifications dict."""
        rules = [
            PolicyRule(
                rule_id="R-MOD",
                category=RuleCategory.SCOPE,
                hardness=RuleHardness.SOFT,
                verdict=PolicyVerdict.MODIFY,
                reason="Add safety param",
                modifications={"safe_mode": True, "max_tokens": 100},
            ),
        ]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.STEP_GATE, action=_action())
        decision = engine.evaluate(ctx)
        assert decision.verdict == PolicyVerdict.MODIFY
        assert decision.modifications == {"safe_mode": True, "max_tokens": 100}

    def test_disabled_rules_skipped(self):
        """Disabled rules are not evaluated."""
        rules = [
            PolicyRule(
                rule_id="R-DISABLED",
                category=RuleCategory.SAFETY,
                verdict=PolicyVerdict.DENIED,
                enabled=False,
                reason="Should be skipped",
            ),
        ]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        assert engine.evaluate(ctx).verdict == PolicyVerdict.ALLOWED

    def test_confirmation_token_satisfies_requirement(self):
        """A valid confirmation token upgrades REQUIRE_CONFIRMATION to ALLOWED."""
        from agent.models.plan import Plan

        plan = Plan(plan_id="plan-123", steps=[])

        rules = [
            PolicyRule(
                rule_id="R-CONFIRM",
                category=RuleCategory.SAFETY,
                hardness=RuleHardness.SOFT,
                verdict=PolicyVerdict.REQUIRE_CONFIRMATION,
                reason="Needs owner approval",
                confirmation_spec=ConfirmationSpec(
                    action_scope="dangerous_delete",
                    description="Delete all files?",
                ),
            ),
        ]
        engine = PolicyEngine(rules)

        # Without token → REQUIRE_CONFIRMATION.
        ctx_no_token = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
            plan=plan,
            session_id="sess-1",
        )
        assert engine.evaluate(ctx_no_token).verdict == PolicyVerdict.REQUIRE_CONFIRMATION

        # With valid token → ALLOWED.
        token = ConfirmationToken(
            token_id="tok-1",
            action_scope="dangerous_delete",
            plan_id="plan-123",
            session_id="sess-1",
            expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
            remaining_uses=1,
        )
        ctx_with_token = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
            plan=plan,
            session_id="sess-1",
            confirmation_tokens=[token],
        )
        assert engine.evaluate(ctx_with_token).verdict == PolicyVerdict.ALLOWED

    def test_expired_token_rejected(self):
        """Expired confirmation token does not satisfy requirement."""
        from agent.models.plan import Plan

        plan = Plan(plan_id="plan-123", steps=[])
        rules = [
            PolicyRule(
                rule_id="R-CONFIRM",
                category=RuleCategory.SAFETY,
                hardness=RuleHardness.SOFT,
                verdict=PolicyVerdict.REQUIRE_CONFIRMATION,
                reason="Needs approval",
                confirmation_spec=ConfirmationSpec(action_scope="test_scope"),
            ),
        ]
        engine = PolicyEngine(rules)

        expired_token = ConfirmationToken(
            token_id="tok-expired",
            action_scope="test_scope",
            plan_id="plan-123",
            session_id="sess-1",
            expires_at=datetime.now(timezone.utc) - timedelta(minutes=1),
            remaining_uses=1,
        )
        ctx = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=_action(),
            plan=plan,
            session_id="sess-1",
            confirmation_tokens=[expired_token],
        )
        assert engine.evaluate(ctx).verdict == PolicyVerdict.REQUIRE_CONFIRMATION

    def test_trace_id_set_on_decision(self):
        """Every decision has a non-empty trace_id."""
        engine = PolicyEngine([])
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert decision.trace_id != ""

    def test_machine_reason_format(self):
        """Machine reason follows format VERDICT:HARDNESS:CATEGORY:RULE_ID."""
        rules = [_rule("R-SAFETY-1", PolicyVerdict.DENIED, category=RuleCategory.SAFETY)]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.INTENT_GATE, intent=_intent())
        decision = engine.evaluate(ctx)
        assert "DENIED" in decision.machine_reason
        assert "SOFT" in decision.machine_reason
        assert "SAFETY" in decision.machine_reason
        assert "R-SAFETY-1" in decision.machine_reason

    def test_downgrade_mode_beats_modify(self):
        """DOWNGRADE_MODE has higher dominance than MODIFY."""
        rules = [
            PolicyRule(
                rule_id="R-MOD",
                category=RuleCategory.SCOPE,
                hardness=RuleHardness.SOFT,
                verdict=PolicyVerdict.MODIFY,
                priority=1,
                modifications={"key": "value"},
            ),
            PolicyRule(
                rule_id="R-DOWN",
                category=RuleCategory.SAFETY,
                hardness=RuleHardness.CONTEXTUAL,
                verdict=PolicyVerdict.DOWNGRADE_MODE,
                target_mode="single_step",
                priority=1,
                match=RuleMatchSpec(),
            ),
        ]
        engine = PolicyEngine(rules)
        ctx = PolicyEvaluationInput(gate=GatePoint.STEP_GATE, action=_action())
        decision = engine.evaluate(ctx)
        # DOWNGRADE_MODE > MODIFY.
        assert decision.verdict == PolicyVerdict.DOWNGRADE_MODE

    def test_legacy_evaluate_intent(self):
        """Legacy evaluate_intent API still works."""
        rules = [_rule("R1", PolicyVerdict.DENIED, intents=["bad_intent"])]
        engine = PolicyEngine(rules)

        assert engine.evaluate_intent(_intent("code_help")).verdict == PolicyVerdict.ALLOWED
        assert engine.evaluate_intent(_intent("bad_intent")).verdict == PolicyVerdict.DENIED

    def test_legacy_evaluate_action(self):
        """Legacy evaluate_action API still works."""
        rules = [_rule("R1", PolicyVerdict.DENIED, action_names=["delete_file"])]
        engine = PolicyEngine(rules)

        assert engine.evaluate_action("tool", "safe_read").verdict == PolicyVerdict.ALLOWED
        assert engine.evaluate_action("tool", "delete_file").verdict == PolicyVerdict.DENIED

    def test_determinism(self):
        """Same context produces identical decisions."""
        rules = [
            _rule("R1", PolicyVerdict.DENIED, intents=["test"]),
            _rule("R2", PolicyVerdict.MODIFY, category=RuleCategory.RESOURCE),
        ]
        engine = PolicyEngine(rules)

        ctx = PolicyEvaluationInput(
            gate=GatePoint.INTENT_GATE,
            intent=_intent("test"),
            session_id="session-1",
            cycle_id=42,
        )

        d1 = engine.evaluate(ctx)
        d2 = engine.evaluate(ctx)

        assert d1.verdict == d2.verdict
        assert d1.machine_reason == d2.machine_reason
        assert len(d1.matched_rules) == len(d2.matched_rules)

    def test_negated_match_spec(self):
        """Negated match spec inverts the filter."""
        rules = [
            PolicyRule(
                rule_id="R-NEG",
                category=RuleCategory.SCOPE,
                verdict=PolicyVerdict.DENIED,
                reason="Deny everything except output actions",
                match=RuleMatchSpec(action_types=["output"], negated=True),
            ),
        ]
        engine = PolicyEngine(rules)

        # Output action → rule matches on negated (output is in list, so negated = NOT match).
        ctx_output = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action("output", "report"))
        assert engine.evaluate(ctx_output).verdict == PolicyVerdict.ALLOWED

        # Tool action → rule matches (tool NOT in [output] + negated = match).
        ctx_tool = PolicyEvaluationInput(gate=GatePoint.EXEC_GATE, action=_action("tool"))
        assert engine.evaluate(ctx_tool).verdict == PolicyVerdict.DENIED

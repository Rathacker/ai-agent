# src/agent/core/policy.py
"""PolicyEngine — multi-gate, deny-dominant, deterministic governance.

Evaluates intents, actions, and plans against an ordered ruleset.
Supports HARD/SOFT/CONTEXTUAL rules, contextual conditions,
confirmation token validation, and full policy trace emission.
"""
from __future__ import annotations

import hashlib
import logging
import time
import uuid
from typing import Any

from agent.models.intent import IntentResult
from agent.models.plan import PlannedAction, Plan, PlanningMode
from agent.models.policy import (
    CATEGORY_RANK,
    ConfirmationToken,
    DecisionScope,
    GatePoint,
    Operator,
    PolicyDecision,
    PolicyRule,
    PolicyTrace,
    PolicyVerdict,
    RuleCondition,
    RuleHardness,
    RuleMatch,
)

logger = logging.getLogger(__name__)

# ── Verdict dominance (higher index = more restrictive) ─────────

_VERDICT_RANK: dict[PolicyVerdict, int] = {
    PolicyVerdict.ALLOWED: 0,
    PolicyVerdict.MODIFY: 1,
    PolicyVerdict.REQUIRE_CONFIRMATION: 2,
    PolicyVerdict.DOWNGRADE_MODE: 3,
    PolicyVerdict.DENIED: 4,
}


class ExecutionContext:
    """Runtime context supplied to the policy engine for contextual rules."""

    __slots__ = (
        "planning_mode", "retry_count", "max_retries",
        "mean_confidence", "error_rate", "is_fallback",
        "prior_denials_this_cycle",
    )

    def __init__(
        self,
        planning_mode: str = "single_step",
        retry_count: int = 0,
        max_retries: int = 2,
        mean_confidence: float = 1.0,
        error_rate: float = 0.0,
        is_fallback: bool = False,
        prior_denials_this_cycle: int = 0,
    ) -> None:
        self.planning_mode = planning_mode
        self.retry_count = retry_count
        self.max_retries = max_retries
        self.mean_confidence = mean_confidence
        self.error_rate = error_rate
        self.is_fallback = is_fallback
        self.prior_denials_this_cycle = prior_denials_this_cycle

    def get_field(self, path: str) -> Any:
        """Resolve a dot-path field for rule conditions."""
        if hasattr(self, path):
            return getattr(self, path)
        return None


class PolicyEvaluationInput:
    """Assembled inputs for a single policy evaluation."""

    __slots__ = (
        "gate", "intent", "plan", "action",
        "capabilities", "owner_prefs", "exec_ctx",
        "session_id", "cycle_id", "confirmation_tokens",
    )

    def __init__(
        self,
        gate: GatePoint,
        intent: IntentResult | None = None,
        plan: Plan | None = None,
        action: PlannedAction | None = None,
        capabilities: list[str] | None = None,
        owner_prefs: dict[str, Any] | None = None,
        exec_ctx: ExecutionContext | None = None,
        session_id: str = "",
        cycle_id: int = 0,
        confirmation_tokens: list[ConfirmationToken] | None = None,
    ) -> None:
        self.gate = gate
        self.intent = intent
        self.plan = plan
        self.action = action
        self.capabilities = capabilities or []
        self.owner_prefs = owner_prefs or {}
        self.exec_ctx = exec_ctx or ExecutionContext()
        self.session_id = session_id
        self.cycle_id = cycle_id
        self.confirmation_tokens = confirmation_tokens or []


class PolicyEngine:
    """Multi-gate policy engine with deny-dominant conflict resolution.

    Rules are sorted by (category_rank, priority, rule_id).
    HARD DENY short-circuits immediately.
    Deny > downgrade_mode > require_confirmation > modify > allowed.
    """

    def __init__(self, rules: list[PolicyRule] | None = None) -> None:
        self._rules = self._sort_rules(rules or [])

    @property
    def rules(self) -> list[PolicyRule]:
        return list(self._rules)

    # ── Public API ──────────────────────────────────────────────

    def evaluate(self, ctx: PolicyEvaluationInput) -> PolicyDecision:
        """Full evaluation with trace. Primary entry point."""
        t0 = time.perf_counter_ns()
        trace_id = str(uuid.uuid4())

        # Phase 1: Collect applicable rules.
        applicable: list[PolicyRule] = []
        skipped: list[str] = []
        for rule in self._rules:
            if not rule.enabled:
                skipped.append(rule.rule_id)
                continue
            if not self._rule_applies(rule, ctx):
                continue
            if not self._conditions_met(rule, ctx.exec_ctx):
                skipped.append(rule.rule_id)
                continue
            applicable.append(rule)

        # Phase 2: Already sorted (from __init__).

        # Phase 3: Evaluate — collect matches, short-circuit on HARD DENY.
        matches: list[RuleMatch] = []
        short_circuited = False

        for rule in applicable:
            conds_met = self._matched_condition_labels(rule, ctx.exec_ctx)
            rm = RuleMatch(
                rule_id=rule.rule_id,
                category=rule.category,
                hardness=rule.hardness,
                verdict=rule.verdict,
                reason=rule.reason,
                conditions_met=conds_met,
            )
            matches.append(rm)

            if (
                rule.verdict == PolicyVerdict.DENIED
                and rule.hardness == RuleHardness.HARD
            ):
                short_circuited = True
                break

        # Phase 4: Resolve — deny-dominant.
        decision = self._resolve(matches, ctx, trace_id)

        # Phase 5: Build trace.
        duration_ns = time.perf_counter_ns() - t0
        trace = PolicyTrace(
            trace_id=trace_id,
            gate=ctx.gate,
            session_id=ctx.session_id,
            cycle_id=ctx.cycle_id,
            evaluation_context_hash=self._context_hash(ctx),
            rules_evaluated=len(applicable),
            rules_matched=matches,
            rules_skipped=skipped,
            short_circuited=short_circuited,
            final_verdict=decision.verdict,
            conflict_resolution_applied=len(matches) > 1,
            resolution_chain=[m.rule_id for m in matches],
            duration_ns=duration_ns,
            owner_explanation=self._owner_explanation(decision),
        )
        decision.trace_id = trace_id

        logger.info(
            "Policy %s at %s: %s (%d rules matched, %dns)",
            trace_id[:8], ctx.gate.value, decision.verdict.value,
            len(matches), duration_ns,
        )
        return decision

    def evaluate_intent(self, intent_result: IntentResult) -> PolicyDecision:
        """Legacy API — evaluate an intent at the INTENT_GATE."""
        ctx = PolicyEvaluationInput(
            gate=GatePoint.INTENT_GATE,
            intent=intent_result,
        )
        return self.evaluate(ctx)

    def evaluate_action(self, action_type: str, action_name: str) -> PolicyDecision:
        """Legacy API — evaluate an action at the EXEC_GATE."""
        action = PlannedAction(
            action_id="legacy",
            action_type=action_type,  # type: ignore[arg-type]
            name=action_name,
        )
        ctx = PolicyEvaluationInput(
            gate=GatePoint.EXEC_GATE,
            action=action,
        )
        return self.evaluate(ctx)

    # ── Private: sorting ────────────────────────────────────────

    @staticmethod
    def _sort_rules(rules: list[PolicyRule]) -> list[PolicyRule]:
        """Sort by (category_rank, priority, rule_id) — deterministic."""
        return sorted(
            rules,
            key=lambda r: (
                CATEGORY_RANK.get(r.category, 99),
                r.priority,
                r.rule_id,
            ),
        )

    # ── Private: matching ───────────────────────────────────────

    @staticmethod
    def _rule_applies(rule: PolicyRule, ctx: PolicyEvaluationInput) -> bool:
        """Check if a rule's match spec applies to the evaluation context."""
        spec = rule.match

        # Gate filter.
        if spec.gates and ctx.gate not in spec.gates:
            return False

        # Intent filter.
        if spec.intents:
            intent_label = ctx.intent.intent if ctx.intent else ""
            if intent_label not in spec.intents:
                return spec.negated

        # Action type filter.
        if spec.action_types:
            action_type = ctx.action.action_type.value if ctx.action else ""
            if action_type not in spec.action_types:
                return spec.negated

        # Action name filter.
        if spec.action_names:
            action_name = ctx.action.name if ctx.action else ""
            if action_name not in spec.action_names:
                return spec.negated

        # Capability filter.
        if spec.capabilities:
            if not any(c in ctx.capabilities for c in spec.capabilities):
                return spec.negated

        # Risk level filter.
        if spec.risk_levels:
            risk = ctx.action.risk_level.value if ctx.action else "low"
            if risk not in spec.risk_levels:
                return spec.negated

        return not spec.negated

    @staticmethod
    def _conditions_met(
        rule: PolicyRule, exec_ctx: ExecutionContext
    ) -> bool:
        """Evaluate all RuleConditions; all must pass (AND semantics)."""
        for cond in rule.match.conditions:
            if not PolicyEngine._eval_condition(cond, exec_ctx):
                return False
        return True

    @staticmethod
    def _eval_condition(cond: RuleCondition, exec_ctx: ExecutionContext) -> bool:
        """Evaluate a single condition predicate."""
        actual = exec_ctx.get_field(cond.field)
        if actual is None:
            return False

        op = cond.operator
        expected = cond.value

        if op == Operator.EQ:
            return actual == expected
        if op == Operator.NEQ:
            return actual != expected
        if op == Operator.LT:
            return actual < expected
        if op == Operator.GT:
            return actual > expected
        if op == Operator.IN:
            return actual in expected
        if op == Operator.NOT_IN:
            return actual not in expected
        if op == Operator.BETWEEN:
            if isinstance(expected, (list, tuple)) and len(expected) == 2:
                return expected[0] <= actual <= expected[1]
            return False

        return False

    @staticmethod
    def _matched_condition_labels(
        rule: PolicyRule, exec_ctx: ExecutionContext
    ) -> list[str]:
        """Return human-readable labels for conditions that matched."""
        labels = []
        for cond in rule.match.conditions:
            if PolicyEngine._eval_condition(cond, exec_ctx):
                labels.append(f"{cond.field} {cond.operator.value} {cond.value}")
        return labels

    # ── Private: conflict resolution ────────────────────────────

    def _resolve(
        self,
        matches: list[RuleMatch],
        ctx: PolicyEvaluationInput,
        trace_id: str,
    ) -> PolicyDecision:
        """Deny-dominant conflict resolution across all matched rules."""
        if not matches:
            return PolicyDecision(
                verdict=PolicyVerdict.ALLOWED,
                reason="No matching rule; default allow.",
                trace_id=trace_id,
            )

        # Find the most restrictive verdict.
        dominant = max(matches, key=lambda m: _VERDICT_RANK[m.verdict])

        # Merge modifications from all MODIFY rules.
        merged_mods: dict[str, Any] = {}
        for m in matches:
            if m.verdict == PolicyVerdict.MODIFY:
                rule = self._find_rule(m.rule_id)
                if rule and rule.modifications:
                    merged_mods.update(rule.modifications)

        # Get confirmation spec from first REQUIRE_CONFIRMATION rule.
        conf_spec = None
        for m in matches:
            if m.verdict == PolicyVerdict.REQUIRE_CONFIRMATION:
                rule = self._find_rule(m.rule_id)
                if rule and rule.confirmation_spec:
                    # Check if a valid token exists.
                    if self._has_valid_token(rule, ctx):
                        continue  # Token satisfies this rule.
                    conf_spec = rule.confirmation_spec
                    break

        # If confirmation was required but token was found, upgrade to ALLOWED.
        if (
            dominant.verdict == PolicyVerdict.REQUIRE_CONFIRMATION
            and conf_spec is None
        ):
            dominant_verdict = PolicyVerdict.ALLOWED
        else:
            dominant_verdict = dominant.verdict

        # Get target mode for DOWNGRADE_MODE.
        required_mode = None
        if dominant_verdict == PolicyVerdict.DOWNGRADE_MODE:
            rule = self._find_rule(dominant.rule_id)
            if rule:
                required_mode = rule.target_mode

        # Build machine reason.
        machine_reason = (
            f"{dominant_verdict.value.upper()}:"
            f"{dominant.hardness.value.upper()}:"
            f"{dominant.category.value.upper()}:"
            f"{dominant.rule_id}"
        )

        return PolicyDecision(
            verdict=dominant_verdict,
            scope=self._infer_scope(ctx),
            matched_rules=matches,
            reason=dominant.reason,
            machine_reason=machine_reason,
            modifications=merged_mods if merged_mods else {},
            required_mode=required_mode,
            irreversible=dominant.hardness == RuleHardness.HARD,
            confirmation_required=conf_spec,
            trace_id=trace_id,
        )

    def _find_rule(self, rule_id: str) -> PolicyRule | None:
        for r in self._rules:
            if r.rule_id == rule_id:
                return r
        return None

    def _has_valid_token(
        self, rule: PolicyRule, ctx: PolicyEvaluationInput
    ) -> bool:
        """Check if any confirmation token satisfies this rule."""
        if not rule.confirmation_spec:
            return False
        scope = rule.confirmation_spec.action_scope
        plan_id = ctx.plan.plan_id if ctx.plan else ""
        for token in ctx.confirmation_tokens:
            if token.is_valid_for(scope, plan_id, ctx.session_id):
                token.consume()
                return True
        return False

    @staticmethod
    def _infer_scope(ctx: PolicyEvaluationInput) -> DecisionScope:
        if ctx.action:
            return DecisionScope.STEP
        if ctx.plan:
            return DecisionScope.PLAN
        return DecisionScope.PLAN

    # ── Private: audit helpers ──────────────────────────────────

    @staticmethod
    def _context_hash(ctx: PolicyEvaluationInput) -> str:
        """Deterministic hash of evaluation inputs for replay verification."""
        parts = [
            ctx.gate.value,
            ctx.intent.intent if ctx.intent else "",
            ctx.plan.plan_id if ctx.plan else "",
            ctx.action.action_id if ctx.action else "",
            str(ctx.cycle_id),
            ctx.session_id,
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    @staticmethod
    def _owner_explanation(decision: PolicyDecision) -> str:
        """Deterministic, template-based explanation for the owner."""
        v = decision.verdict
        reason = decision.reason or "No specific reason."

        if v == PolicyVerdict.DENIED:
            return f"Action blocked: {reason}"
        if v == PolicyVerdict.REQUIRE_CONFIRMATION:
            return f"This action requires your approval: {reason}"
        if v == PolicyVerdict.DOWNGRADE_MODE:
            target = decision.required_mode or "simpler mode"
            return f"Reducing complexity to {target}: {reason}"
        if v == PolicyVerdict.MODIFY:
            mods = ", ".join(decision.modifications.keys()) if decision.modifications else "unknown"
            return f"Action allowed with modifications ({mods}): {reason}"
        return "Action permitted."

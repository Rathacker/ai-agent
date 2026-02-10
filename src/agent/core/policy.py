# src/agent/core/policy.py
"""PolicyEngine — rule evaluation against owner-defined policies.

Evaluates actions and intents against a ruleset.
First matching rule (by priority) wins; default is ALLOW.
"""
from __future__ import annotations

import logging

from agent.models.intent import IntentResult
from agent.models.policy import PolicyDecision, PolicyRule, PolicyVerdict

logger = logging.getLogger(__name__)


class PolicyEngine:
    """Evaluates intents and actions against an ordered ruleset.

    Rules are sorted by priority (lower = higher priority).
    First matching rule wins.  If no rule matches, the default is ALLOW.
    """

    def __init__(self, rules: list[PolicyRule] | None = None) -> None:
        self._rules = sorted(rules or [], key=lambda r: r.priority)

    @property
    def rules(self) -> list[PolicyRule]:
        return list(self._rules)

    def evaluate_intent(self, intent_result: IntentResult) -> PolicyDecision:
        """Evaluate an intent against the ruleset (pre-plan gate)."""
        for rule in self._rules:
            if self._matches_intent(rule, intent_result.intent):
                logger.info(
                    "Policy rule %s matched intent '%s' → %s",
                    rule.rule_id,
                    intent_result.intent,
                    rule.verdict.value,
                )
                return PolicyDecision(
                    verdict=rule.verdict,
                    matched_rule=rule,
                    reason=rule.reason,
                )
        return PolicyDecision(verdict=PolicyVerdict.ALLOWED, reason="No matching rule; default allow.")

    def evaluate_action(self, action_type: str, action_name: str) -> PolicyDecision:
        """Evaluate a specific action against the ruleset (per-action gate)."""
        for rule in self._rules:
            if self._matches_action(rule, action_type):
                logger.info(
                    "Policy rule %s matched action type '%s' (%s) → %s",
                    rule.rule_id,
                    action_type,
                    action_name,
                    rule.verdict.value,
                )
                return PolicyDecision(
                    verdict=rule.verdict,
                    matched_rule=rule,
                    reason=rule.reason,
                )
        return PolicyDecision(verdict=PolicyVerdict.ALLOWED, reason="No matching rule; default allow.")

    # ── Private helpers ─────────────────────────────────────────

    @staticmethod
    def _matches_intent(rule: PolicyRule, intent: str) -> bool:
        if not rule.match_intents:
            return True  # empty = match all
        return intent in rule.match_intents

    @staticmethod
    def _matches_action(rule: PolicyRule, action_type: str) -> bool:
        if not rule.match_action_types:
            return True  # empty = match all
        return action_type in rule.match_action_types

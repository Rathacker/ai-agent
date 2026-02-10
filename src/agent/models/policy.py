# src/agent/models/policy.py
"""Policy data models — rule matching, deny/allow/confirm decisions."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class PolicyVerdict(str, Enum):
    """Outcome of a policy evaluation."""

    ALLOWED = "allowed"
    REQUIRES_CONFIRMATION = "requires_confirmation"
    DENIED = "denied"


class PolicyRule(BaseModel):
    """A single owner-defined policy rule.

    Rules are evaluated in priority order (lower number = higher priority).
    First matching rule wins.
    """

    rule_id: str
    description: str = ""
    priority: int = Field(default=100, ge=0)
    match_intents: list[str] = Field(
        default_factory=list,
        description="Intent labels this rule applies to. Empty = match all.",
    )
    match_action_types: list[str] = Field(
        default_factory=list,
        description="Action types this rule applies to. Empty = match all.",
    )
    verdict: PolicyVerdict = PolicyVerdict.ALLOWED
    reason: str = Field(
        default="",
        description="Human-readable reason shown to owner on deny/confirm.",
    )


class PolicyDecision(BaseModel):
    """Result of evaluating an action or intent against the policy ruleset."""

    verdict: PolicyVerdict
    matched_rule: PolicyRule | None = None
    reason: str = ""
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context for the audit trail.",
    )

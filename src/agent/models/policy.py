# src/agent/models/policy.py
"""Policy data models — rule matching, governance decisions, confirmation tokens.

Extended to support multi-gate evaluation, deny-dominant conflict resolution,
contextual rules, confirmation system, and full audit tracing.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enumerations ────────────────────────────────────────────────


class PolicyVerdict(str, Enum):
    """Outcome of a policy evaluation."""

    ALLOWED = "allowed"
    DENIED = "denied"
    MODIFY = "modify"
    REQUIRE_CONFIRMATION = "require_confirmation"
    DOWNGRADE_MODE = "downgrade_mode"


class GatePoint(str, Enum):
    """Where in the pipeline a policy evaluation occurs."""

    INTENT_GATE = "intent_gate"
    STEP_GATE = "step_gate"
    PLAN_GATE = "plan_gate"
    EXEC_GATE = "exec_gate"


class RuleCategory(str, Enum):
    """Rule categories ordered by evaluation rank (lower = evaluated first)."""

    AUTHORITY = "authority"    # rank 0
    SAFETY = "safety"          # rank 1
    SCOPE = "scope"            # rank 2
    CAPABILITY = "capability"  # rank 3
    RESOURCE = "resource"      # rank 4
    IDENTITY = "identity"      # rank 5


# Evaluation-order rank for each category.
CATEGORY_RANK: dict[RuleCategory, int] = {
    RuleCategory.AUTHORITY: 0,
    RuleCategory.SAFETY: 1,
    RuleCategory.SCOPE: 2,
    RuleCategory.CAPABILITY: 3,
    RuleCategory.RESOURCE: 4,
    RuleCategory.IDENTITY: 5,
}


class RuleHardness(str, Enum):
    """How strictly a rule is enforced."""

    HARD = "hard"              # Inviolable; cannot be disabled or overridden
    SOFT = "soft"              # Owner may confirm to bypass
    CONTEXTUAL = "contextual"  # Activates based on runtime conditions


class Operator(str, Enum):
    """Comparison operators for rule conditions."""

    LT = "lt"
    GT = "gt"
    EQ = "eq"
    NEQ = "neq"
    IN = "in"
    NOT_IN = "not_in"
    BETWEEN = "between"


class DecisionScope(str, Enum):
    """How broadly a policy decision applies."""

    PLAN = "plan"
    STEP = "step"
    CAPABILITY = "capability"
    SESSION = "session"


class TokenStatus(str, Enum):
    """Lifecycle state of a confirmation token."""

    VALID = "valid"
    USED = "used"
    EXPIRED = "expired"
    REVOKED = "revoked"


# ── Rule condition & matching ───────────────────────────────────


class RuleCondition(BaseModel):
    """A single predicate evaluated against the execution context."""

    field: str = Field(
        ..., description="Dot-path into ExecutionContext (e.g., 'mean_confidence')."
    )
    operator: Operator
    value: Any = Field(..., description="Comparison target.")


class RuleMatchSpec(BaseModel):
    """Defines what a rule matches against."""

    gates: list[GatePoint] = Field(
        default_factory=list,
        description="Which gate points this rule applies at. Empty = all.",
    )
    intents: list[str] = Field(
        default_factory=list,
        description="Intent labels. Empty = all.",
    )
    action_types: list[str] = Field(
        default_factory=list,
        description="Action type values. Empty = all.",
    )
    action_names: list[str] = Field(
        default_factory=list,
        description="Specific action names. Empty = all.",
    )
    capabilities: list[str] = Field(
        default_factory=list,
        description="Capability names. Empty = all.",
    )
    risk_levels: list[str] = Field(
        default_factory=list,
        description="Risk levels to trigger on. Empty = all.",
    )
    conditions: list[RuleCondition] = Field(
        default_factory=list,
        description="Contextual predicates. Empty = always match.",
    )
    negated: bool = Field(
        default=False,
        description="If true, rule matches when spec does NOT match.",
    )


# ── Confirmation system ─────────────────────────────────────────


class ConfirmationSpec(BaseModel):
    """Details of what confirmation is required."""

    action_scope: str = Field(
        ..., description="What is being confirmed (action_id or capability name)."
    )
    required_level: str = Field(
        default="explicit_approve",
        description="'explicit_approve' or 'blanket_approve'.",
    )
    max_approvals: int = Field(default=1, ge=1)
    ttl_seconds: int = Field(default=300, ge=1)
    description: str = Field(
        default="", description="Owner-facing explanation of what is being approved."
    )


class ConfirmationToken(BaseModel):
    """A scoped, time-limited approval token."""

    token_id: str
    action_scope: str
    plan_id: str
    session_id: str
    issued_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: datetime
    remaining_uses: int = Field(default=1, ge=0)
    binding_hash: str = Field(
        default="", description="HMAC binding for tamper evidence."
    )
    status: TokenStatus = TokenStatus.VALID

    def is_valid_for(
        self, action_scope: str, plan_id: str, session_id: str
    ) -> bool:
        """Check if this token is valid for the given scope."""
        if self.status != TokenStatus.VALID:
            return False
        if self.remaining_uses <= 0:
            return False
        if datetime.now(timezone.utc) > self.expires_at:
            return False
        if self.action_scope != action_scope:
            return False
        if self.plan_id != plan_id:
            return False
        if self.session_id != session_id:
            return False
        return True

    def consume(self) -> None:
        """Use one approval. Marks as USED if exhausted."""
        self.remaining_uses -= 1
        if self.remaining_uses <= 0:
            self.status = TokenStatus.USED


# ── Policy rule ─────────────────────────────────────────────────


class PolicyRule(BaseModel):
    """A single policy rule with category, hardness, and structured matching.

    Rules are evaluated in order: (category_rank ASC, priority ASC, rule_id ASC).
    """

    rule_id: str
    category: RuleCategory = RuleCategory.SCOPE
    hardness: RuleHardness = RuleHardness.SOFT
    priority: int = Field(default=100, ge=0)
    description: str = ""
    match: RuleMatchSpec = Field(default_factory=RuleMatchSpec)
    verdict: PolicyVerdict = PolicyVerdict.ALLOWED
    reason: str = Field(
        default="",
        description="Human-readable reason shown to owner on deny/confirm.",
    )
    modifications: dict[str, Any] = Field(
        default_factory=dict,
        description="Parameter overrides for MODIFY verdict.",
    )
    target_mode: str | None = Field(
        default=None,
        description="Target planning mode for DOWNGRADE_MODE verdict.",
    )
    confirmation_spec: ConfirmationSpec | None = None
    enabled: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)

    # Legacy compatibility: keep match_intents / match_action_types
    # as shortcuts that populate the RuleMatchSpec.
    @property
    def match_intents(self) -> list[str]:
        return self.match.intents

    @property
    def match_action_types(self) -> list[str]:
        return self.match.action_types


# ── Policy decision ─────────────────────────────────────────────


class RuleMatch(BaseModel):
    """Record of a single rule that matched during evaluation."""

    rule_id: str
    category: RuleCategory
    hardness: RuleHardness
    verdict: PolicyVerdict
    reason: str = ""
    conditions_met: list[str] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    """Result of evaluating against the policy ruleset."""

    verdict: PolicyVerdict
    scope: DecisionScope = DecisionScope.STEP
    matched_rules: list[RuleMatch] = Field(default_factory=list)
    reason: str = ""
    machine_reason: str = Field(
        default="",
        description="Structured reason code (e.g., 'DENY:HARD:SAFETY:PE-HR3').",
    )
    modifications: dict[str, Any] = Field(default_factory=dict)
    required_mode: str | None = None
    irreversible: bool = False
    confirmation_required: ConfirmationSpec | None = None
    trace_id: str = ""
    context: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional context for the audit trail.",
    )

    # Legacy compatibility.
    @property
    def matched_rule(self) -> PolicyRule | None:
        """Return first matched rule as legacy PolicyRule (best-effort)."""
        if not self.matched_rules:
            return None
        rm = self.matched_rules[0]
        return PolicyRule(
            rule_id=rm.rule_id,
            category=rm.category,
            hardness=rm.hardness,
            verdict=rm.verdict,
            reason=rm.reason,
        )


# ── Policy trace (audit) ───────────────────────────────────────


class PolicyTrace(BaseModel):
    """Full audit trail of a policy evaluation."""

    trace_id: str
    gate: GatePoint
    session_id: str = ""
    cycle_id: int = 0
    evaluation_context_hash: str = ""
    rules_evaluated: int = 0
    rules_matched: list[RuleMatch] = Field(default_factory=list)
    rules_skipped: list[str] = Field(default_factory=list)
    short_circuited: bool = False
    final_verdict: PolicyVerdict = PolicyVerdict.ALLOWED
    conflict_resolution_applied: bool = False
    resolution_chain: list[str] = Field(default_factory=list)
    duration_ns: int = 0
    owner_explanation: str = ""

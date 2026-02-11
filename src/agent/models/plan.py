# src/agent/models/plan.py
"""Planning and execution data models.

Extended to support:
- Multi-mode planning (SINGLE_STEP, LINEAR, DAG, FALLBACK)
- Risk levels and step source tracking
- Full execution lifecycle (StepStatus, FailureClass, RetryPolicy)
- Rich execution trace with outcome classification
"""
from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, Field


# ── Planning enumerations ──────────────────────────────────────


class ActionType(str, Enum):
    """Enumeration of action dispatch targets."""

    TOOL = "tool"
    PLUGIN = "plugin"
    LLM = "llm"
    MEMORY = "memory"
    OUTPUT = "output"


class PlanningMode(str, Enum):
    """Planning complexity modes — capability-adaptive."""

    SINGLE_STEP = "single_step"
    LINEAR = "linear"
    DAG = "dag"
    FALLBACK = "fallback"


class RiskLevel(str, Enum):
    """Risk classification for individual actions."""

    LOW = "low"            # Read-only, reversible, no side effects
    MEDIUM = "medium"      # State-modifying but reversible
    HIGH = "high"          # Irreversible or externally visible
    CRITICAL = "critical"  # Destructive, security-sensitive


class StepSource(str, Enum):
    """How this step was produced."""

    DETERMINISTIC = "deterministic"  # Template / heuristic
    LLM_GENERATED = "llm_generated"  # LLM proposed, then validated
    TEMPLATE = "template"            # Pre-built action template


# ── Execution lifecycle enumerations ───────────────────────────


class StepStatus(str, Enum):
    """Step lifecycle state."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    ABORTED = "aborted"
    RETRYING = "retrying"


class FailureClass(str, Enum):
    """Classification of step failures."""

    TRANSIENT = "transient"                    # Retryable (network, temp unavailability)
    PERMANENT = "permanent"                    # Non-retryable (bad params, missing resource)
    POLICY_VIOLATION = "policy_violation"       # Unapproved action → abort
    CAPABILITY_UNAVAILABLE = "capability_unavailable"  # Handler missing
    TIMEOUT = "timeout"                        # Exceeded action budget
    UNEXPECTED = "unexpected"                  # Unhandled exception
    RESOURCE_EXHAUSTED = "resource_exhausted"  # Memory/CPU/quota → abort


class EscalationAction(str, Enum):
    """What the executor does after a failure."""

    RETRY = "retry"
    SKIP_DEPENDENTS = "skip_dependents"
    ABORT_PLAN = "abort_plan"
    DOWNGRADE_AND_ABORT = "downgrade_and_abort"


class ExecutionOutcome(str, Enum):
    """Final result of executing an entire plan."""

    SUCCESS = "success"      # All steps completed
    PARTIAL = "partial"      # Some succeeded, some failed/skipped
    FAILED = "failed"        # Critical step failed, objectives not met
    ABORTED = "aborted"      # Halted by policy violation / timeout / critical failure


class PreconditionType(str, Enum):
    """Types of step preconditions."""

    DEPENDENCY_SUCCEEDED = "dependency_succeeded"
    CAPABILITY_AVAILABLE = "capability_available"
    CONTEXT_FIELD = "context_field"


# ── Retry & precondition schemas ───────────────────────────────


class RetryPolicy(BaseModel):
    """Per-action retry configuration."""

    max_attempts: int = Field(
        default=1, ge=1,
        description="Total attempts (1 = no retry).",
    )
    retryable_failures: list[FailureClass] = Field(
        default_factory=lambda: [FailureClass.TRANSIENT],
        description="Which failure classes trigger retry.",
    )
    backoff_base_ms: int = Field(default=500, ge=0)
    backoff_multiplier: float = Field(default=2.0, ge=1.0)
    max_backoff_ms: int = Field(default=8000, ge=0)
    retry_on_timeout: bool = Field(default=False)


class Precondition(BaseModel):
    """A condition checked before step dispatch."""

    type: PreconditionType
    target: str = Field(
        ..., description="Dependency action_id, capability name, or context field path.",
    )
    operator: str | None = Field(
        default=None, description="For CONTEXT_FIELD: eq, gt, lt, etc.",
    )
    value: Any | None = Field(
        default=None, description="Expected value for CONTEXT_FIELD.",
    )


# ── Action & Plan ──────────────────────────────────────────────


class PlannedAction(BaseModel):
    """A single step in an execution plan."""

    action_id: str = Field(..., description="Unique identifier within the plan.")
    action_type: ActionType = Field(..., description="Dispatch target category.")
    name: str = Field(..., description="Human-readable action name.")
    parameters: dict[str, Any] = Field(
        default_factory=dict, description="Parameters passed to the action handler.",
    )
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of actions that must complete before this one.",
    )
    description: str = Field(
        default="", description="Why this action is in the plan.",
    )
    risk_level: RiskLevel = Field(
        default=RiskLevel.LOW, description="Risk classification.",
    )
    reversible: bool = Field(
        default=True, description="Whether this action can be undone.",
    )
    requires_confirmation: bool = Field(
        default=False, description="Pre-resolved from policy rules.",
    )
    timeout_ms: int = Field(
        default=0, ge=0,
        description="Per-action budget; 0 = use default.",
    )
    retry_eligible: bool = Field(
        default=True,
        description="Whether executor may retry on transient failure.",
    )
    retry_policy: RetryPolicy = Field(
        default_factory=RetryPolicy,
        description="Per-action retry configuration.",
    )
    preconditions: list[Precondition] = Field(
        default_factory=list,
        description="Conditions checked before dispatch.",
    )
    expected_side_effects: list[str] = Field(
        default_factory=list,
        description="Declared side effects for audit.",
    )
    source: StepSource = Field(
        default=StepSource.DETERMINISTIC,
        description="How this step was produced.",
    )
    policy_trace_id: str = Field(
        default="", description="Links to the PolicyTrace that approved this action.",
    )


class Plan(BaseModel):
    """An ordered, inspectable sequence of actions produced by the planner."""

    plan_id: str = Field(..., description="Unique plan identifier.")
    mode: PlanningMode = Field(
        default=PlanningMode.SINGLE_STEP,
        description="Planning mode that produced this plan.",
    )
    steps: list[PlannedAction] = Field(
        default_factory=list, description="Ordered list of planned actions.",
    )
    rationale: str = Field(
        default="", description="Why this plan was chosen over alternatives.",
    )
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0,
        description="Planner's assessed plan quality.",
    )
    alternatives_considered: int = Field(
        default=0, ge=0,
        description="Count of rejected alternatives.",
    )
    planning_duration_ms: int = Field(
        default=0, ge=0, description="Wall-clock time spent planning.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Extensible metadata.",
    )
    version: str = Field(
        default="2.0", description="Plan schema version.",
    )


# ── Execution results ─────────────────────────────────────────


class RetryRecord(BaseModel):
    """Details of a single retry attempt."""

    attempt: int = Field(..., ge=1, description="1-indexed attempt number.")
    failure_class: FailureClass
    message: str = ""
    backoff_ms: int = Field(default=0, ge=0)
    action: str = Field(
        default="retried",
        description="'retried' | 'exhausted' | 'non_retryable'.",
    )


class StepError(BaseModel):
    """Structured error information for a failed step."""

    failure_class: FailureClass
    message: str = ""
    exception_type: str | None = None
    retried: bool = False
    retry_history: list[RetryRecord] = Field(default_factory=list)
    escalation: EscalationAction = EscalationAction.SKIP_DEPENDENTS


class StepTiming(BaseModel):
    """Timing information for a single step."""

    logical_order: int = Field(default=0, ge=0, description="Position in execution sequence.")
    queued_at_ns: int = Field(default=0, description="perf_counter when step entered queue.")
    started_at_ns: int = Field(default=0, description="perf_counter when dispatch began.")
    completed_at_ns: int = Field(default=0, description="perf_counter when step resolved.")
    wall_ms: int = Field(default=0, ge=0, description="Total wall-clock duration.")
    handler_ms: int = Field(default=0, ge=0, description="Time inside the capability handler.")
    timeout_enforced: bool = Field(default=False)


class StepResult(BaseModel):
    """Outcome of executing a single planned action."""

    action_id: str
    status: StepStatus = StepStatus.PENDING
    output: Any = None
    error: StepError | None = None
    attempts: int = Field(default=1, ge=1)
    timing: StepTiming = Field(default_factory=StepTiming)
    side_effects_declared: list[str] = Field(default_factory=list)
    side_effects_observed: list[str] = Field(default_factory=list)
    policy_trace_id: str = ""

    # Legacy compatibility.
    @property
    def success(self) -> bool:
        return self.status == StepStatus.COMPLETED

    @property
    def duration_ms(self) -> int:
        return self.timing.wall_ms


# Backward-compatible alias.
ActionResult = StepResult


class ExecutionTrace(BaseModel):
    """Complete trace of a plan execution — input to reflection."""

    plan_id: str
    session_id: str = ""
    cycle_id: int = 0
    mode: PlanningMode = PlanningMode.SINGLE_STEP
    results: list[StepResult] = Field(default_factory=list)
    outcome: ExecutionOutcome = ExecutionOutcome.SUCCESS
    total_wall_ms: int = 0
    total_handler_ms: int = 0
    actions_completed: int = 0
    actions_failed: int = 0
    actions_skipped: int = 0
    retries_total: int = 0
    plan_timeout_hit: bool = False
    downgrade_triggered: bool = False
    failure_summary: str = ""
    trace_hash: str = ""

    # Legacy compatibility.
    @property
    def has_errors(self) -> bool:
        return self.outcome not in (ExecutionOutcome.SUCCESS,)

    @staticmethod
    def compute_hash(
        plan_id: str,
        mode: PlanningMode,
        results: list[StepResult],
        outcome: ExecutionOutcome,
    ) -> str:
        """SHA-256 of deterministic trace fields (excludes wall-clock timings)."""
        parts = [plan_id, mode.value]
        for r in results:
            fc = r.error.failure_class.value if r.error else "ok"
            parts.append(f"{r.action_id}|{r.status.value}|{r.attempts}|{fc}")
        parts.append(outcome.value)
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


# ── Capability bindings (used by executor) ─────────────────────


class ExecutionConfig(BaseModel):
    """Runtime configuration passed to the executor."""

    plan_timeout_ms: int = Field(default=30_000, ge=0)
    default_action_timeout_ms: int = Field(default=10_000, ge=0)
    max_retries_per_cycle: int = Field(default=3, ge=0)
    is_fallback: bool = False
    session_id: str = ""
    cycle_id: int = 0
    downgrade_active: bool = False
    max_failed_steps_before_downgrade: int = Field(default=3, ge=1)

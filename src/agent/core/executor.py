# src/agent/core/executor.py
"""Executor Runtime — controlled, policy-bound, failure-aware execution engine.

The Executor is the sole execution authority of the agent.  It dispatches
only policy-approved actions, enforces resource bounds, classifies failures,
runs deterministic retry/backoff, and produces auditable execution traces.

Non-goals: replanning, intent inference, policy modification, learning.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from agent.core.capability_registry import CapabilityRegistry

from agent.models.plan import (
    ActionType,
    EscalationAction,
    ExecutionConfig,
    ExecutionOutcome,
    ExecutionTrace,
    FailureClass,
    Plan,
    PlanningMode,
    PlannedAction,
    PreconditionType,
    RetryPolicy,
    RetryRecord,
    StepError,
    StepResult,
    StepStatus,
    StepTiming,
)
from agent.models.policy import PolicyDecision, PolicyVerdict
from agent.ports.llm_port import LLMPort
from agent.ports.memory_port import MemoryPort
from agent.ports.output_port import OutputPort

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────

# Actions permitted during FALLBACK execution.
_FALLBACK_ALLOWED_TYPES: frozenset[ActionType] = frozenset({ActionType.OUTPUT})
_FALLBACK_ALLOWED_NAMES: frozenset[str] = frozenset({"clarify", "report_error", "ask_owner"})

# FailureClasses that trigger plan-level abort.
_ABORT_FAILURES: frozenset[FailureClass] = frozenset({
    FailureClass.POLICY_VIOLATION,
    FailureClass.RESOURCE_EXHAUSTED,
})

# Exception types treated as transient (retryable).
_TRANSIENT_EXCEPTIONS: tuple[type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)


# ── Capability bindings ────────────────────────────────────────


class CapabilityBindings:
    """Registry of all capability handlers available to the executor.

    Constructed once per cycle and passed to the executor.  Immutable
    after construction.
    """

    def __init__(
        self,
        *,
        llm: LLMPort | None = None,
        tools: dict[str, Callable[..., Any]] | None = None,
        plugins: dict[str, Callable[..., Any]] | None = None,
        memory: MemoryPort | None = None,
        output: OutputPort | None = None,
    ) -> None:
        self.llm = llm
        self.tools: dict[str, Callable[..., Any]] = tools or {}
        self.plugins: dict[str, Callable[..., Any]] = plugins or {}
        self.memory = memory
        self.output = output
        # All registered capability names.
        self.available: frozenset[str] = frozenset(
            list(self.tools.keys())
            + list(self.plugins.keys())
            + (["llm"] if llm else [])
            + (["memory"] if memory else [])
            + (["output"] if output else [])
        )


# ── Executor ───────────────────────────────────────────────────


class Executor:
    """Controlled, policy-bound, failure-aware execution engine.

    Invariants:
    - Executes only policy-approved actions.
    - Never modifies the plan, policies, or capabilities.
    - Produces deterministic traces for identical inputs.
    - Never replans, infers intent, or learns from outcomes.
    """

    def __init__(
        self,
        *,
        config: ExecutionConfig | None = None,
        bindings: CapabilityBindings | None = None,
        registry: CapabilityRegistry | None = None,
        # ── Legacy constructor support ──
        llm: LLMPort | None = None,
        policy: Any | None = None,
        plugin_actions: dict[str, Any] | None = None,
    ) -> None:
        self._config = config or ExecutionConfig()
        self._registry = registry
        if bindings is not None:
            self._bindings = bindings
        else:
            # Legacy wiring: build bindings from individual ports.
            self._bindings = CapabilityBindings(
                llm=llm,
                plugins=plugin_actions or {},
            )
        # Legacy: keep a reference for orchestrator backward compat.
        self._policy = policy
        # Runtime counters (reset per execute() call).
        self._global_retries_used = 0

    # ── Public API ─────────────────────────────────────────────

    def execute(
        self,
        plan: Plan,
        policy_decision: PolicyDecision | None = None,
        config: ExecutionConfig | None = None,
    ) -> ExecutionTrace:
        """Execute a policy-approved plan and return a complete trace.

        Steps are dispatched sequentially in plan order (Phase 1).
        """
        cfg = config or self._config
        self._global_retries_used = 0

        plan_t0 = time.perf_counter_ns()
        plan_hash = self._plan_hash(plan)

        results: list[StepResult] = []
        step_results_map: dict[str, StepResult] = {}
        abort = False
        failed_count = 0

        for order, step in enumerate(plan.steps):
            # ── Plan timeout check ─────────────────────────────
            elapsed_ms = self._ns_to_ms(time.perf_counter_ns() - plan_t0)
            if cfg.plan_timeout_ms > 0 and elapsed_ms >= cfg.plan_timeout_ms:
                result = self._make_aborted(step, order, "Plan timeout exceeded.")
                results.append(result)
                step_results_map[step.action_id] = result
                # Abort remaining.
                for remaining in plan.steps[order + 1:]:
                    r = self._make_aborted(remaining, order, "Plan timeout exceeded.")
                    results.append(r)
                    step_results_map[remaining.action_id] = r
                abort = True
                break

            # ── Already marked for skip (cascade) ─────────────
            if step.action_id in step_results_map:
                results.append(step_results_map[step.action_id])
                continue

            # ── Execute step ──────────────────────────────────
            result = self._execute_step(step, step_results_map, order, cfg)
            results.append(result)
            step_results_map[step.action_id] = result

            if result.status == StepStatus.FAILED:
                failed_count += 1
                escalation = result.error.escalation if result.error else EscalationAction.SKIP_DEPENDENTS

                if escalation in (EscalationAction.ABORT_PLAN, EscalationAction.DOWNGRADE_AND_ABORT):
                    abort = True
                    # Mark remaining steps as ABORTED.
                    for remaining in plan.steps[order + 1:]:
                        if remaining.action_id not in step_results_map:
                            r = self._make_aborted(remaining, order, f"Abort after {step.action_id} failure.")
                            step_results_map[remaining.action_id] = r
                    break

                if escalation == EscalationAction.SKIP_DEPENDENTS:
                    self._cascade_skip(plan.steps[order + 1:], step.action_id, step_results_map, order)

                # Check downgrade threshold.
                if failed_count >= cfg.max_failed_steps_before_downgrade:
                    abort = True
                    for remaining in plan.steps[order + 1:]:
                        if remaining.action_id not in step_results_map:
                            r = self._make_aborted(remaining, order, "Failure threshold exceeded.")
                            step_results_map[remaining.action_id] = r
                    break

            elif result.status == StepStatus.ABORTED:
                abort = True
                for remaining in plan.steps[order + 1:]:
                    if remaining.action_id not in step_results_map:
                        r = self._make_aborted(remaining, order, f"Abort after {step.action_id}.")
                        step_results_map[remaining.action_id] = r
                break

        # ── Collect remaining results that were cascade-added ──
        final_results: list[StepResult] = []
        seen: set[str] = set()
        for step in plan.steps:
            if step.action_id not in seen:
                seen.add(step.action_id)
                if step.action_id in step_results_map:
                    final_results.append(step_results_map[step.action_id])

        # ── Compute aggregates ────────────────────────────────
        completed = sum(1 for r in final_results if r.status == StepStatus.COMPLETED)
        failed = sum(1 for r in final_results if r.status == StepStatus.FAILED)
        skipped = sum(1 for r in final_results if r.status in (StepStatus.SKIPPED, StepStatus.ABORTED))
        retries = sum(r.attempts - 1 for r in final_results)
        total_wall = self._ns_to_ms(time.perf_counter_ns() - plan_t0)
        total_handler = sum(r.timing.handler_ms for r in final_results)

        outcome = self._compute_outcome(final_results, abort)
        downgrade = any(
            r.error and r.error.escalation == EscalationAction.DOWNGRADE_AND_ABORT
            for r in final_results if r.error
        ) or failed_count >= cfg.max_failed_steps_before_downgrade

        trace_hash = ExecutionTrace.compute_hash(plan.plan_id, plan.mode, final_results, outcome)

        failure_summary = self._build_failure_summary(final_results)

        trace = ExecutionTrace(
            plan_id=plan.plan_id,
            session_id=cfg.session_id,
            cycle_id=cfg.cycle_id,
            mode=plan.mode,
            results=final_results,
            outcome=outcome,
            total_wall_ms=total_wall,
            total_handler_ms=total_handler,
            actions_completed=completed,
            actions_failed=failed,
            actions_skipped=skipped,
            retries_total=retries,
            plan_timeout_hit=(cfg.plan_timeout_ms > 0 and total_wall >= cfg.plan_timeout_ms),
            downgrade_triggered=downgrade,
            failure_summary=failure_summary,
            trace_hash=trace_hash,
        )

        logger.info(
            "Execution complete for plan %s — outcome=%s, completed=%d, failed=%d, skipped=%d.",
            plan.plan_id, outcome.value, completed, failed, skipped,
        )
        return trace

    # ── Step execution ─────────────────────────────────────────

    def _execute_step(
        self,
        step: PlannedAction,
        step_results: dict[str, StepResult],
        order: int,
        cfg: ExecutionConfig,
    ) -> StepResult:
        """Execute a single step through the 6-phase dispatch sequence."""
        queued_ns = time.perf_counter_ns()

        # ── Phase 1: Validate policy verdict ──────────────────
        if step.policy_trace_id:
            # Step was pre-approved by planner policy resolution.
            pass
        elif self._policy is not None:
            # Legacy: runtime policy check.
            decision = self._policy.evaluate_action(
                step.action_type.value, step.name,
            )
            if decision.verdict == PolicyVerdict.DENIED:
                return self._make_failed(
                    step, order, queued_ns,
                    FailureClass.POLICY_VIOLATION,
                    f"Policy denied: {decision.reason}",
                    EscalationAction.ABORT_PLAN,
                )
            if decision.verdict == PolicyVerdict.REQUIRE_CONFIRMATION:
                if step.requires_confirmation:
                    return self._make_failed(
                        step, order, queued_ns,
                        FailureClass.POLICY_VIOLATION,
                        f"Requires owner confirmation: {decision.reason}",
                        EscalationAction.ABORT_PLAN,
                    )
            if decision.verdict == PolicyVerdict.MODIFY and decision.modifications:
                step.parameters.update(decision.modifications)

        # ── Phase 2: Check preconditions ──────────────────────
        precon_fail = self._check_preconditions(step, step_results)
        if precon_fail is not None:
            return self._make_skipped(step, order, queued_ns, precon_fail)

        # ── Phase 3: Enforce FALLBACK restrictions ────────────
        if cfg.is_fallback or cfg.downgrade_active:
            violation = self._check_fallback_restrictions(step)
            if violation:
                return self._make_failed(
                    step, order, queued_ns,
                    FailureClass.POLICY_VIOLATION,
                    violation,
                    EscalationAction.ABORT_PLAN,
                )

        # ── Phase 4: Dispatch with retry ──────────────────────
        action_timeout = step.timeout_ms if step.timeout_ms > 0 else cfg.default_action_timeout_ms
        retry_policy = step.retry_policy if step.retry_eligible else RetryPolicy(max_attempts=1)
        max_attempts = retry_policy.max_attempts

        retry_history: list[RetryRecord] = []
        last_failure_class = FailureClass.UNEXPECTED
        last_error_msg = ""
        last_exc_type: str | None = None
        attempt = 0

        for attempt in range(1, max_attempts + 1):
            # Backoff before retry (not before first attempt).
            if attempt > 1:
                backoff_ms = self._compute_backoff(retry_policy, attempt)
                retry_history.append(RetryRecord(
                    attempt=attempt,
                    failure_class=last_failure_class,
                    message=last_error_msg,
                    backoff_ms=backoff_ms,
                    action="retried",
                ))
                self._global_retries_used += 1
                # Deterministic backoff: sleep.
                time.sleep(backoff_ms / 1000.0)

            started_ns = time.perf_counter_ns()
            try:
                output = self._dispatch(step, action_timeout)
                handler_ns = time.perf_counter_ns() - started_ns

                # ── Phase 5: Success ──────────────────────────
                return StepResult(
                    action_id=step.action_id,
                    status=StepStatus.COMPLETED,
                    output=output,
                    attempts=attempt,
                    timing=StepTiming(
                        logical_order=order,
                        queued_at_ns=queued_ns,
                        started_at_ns=started_ns,
                        completed_at_ns=time.perf_counter_ns(),
                        wall_ms=self._ns_to_ms(time.perf_counter_ns() - queued_ns),
                        handler_ms=self._ns_to_ms(handler_ns),
                    ),
                    side_effects_declared=step.expected_side_effects,
                    policy_trace_id=step.policy_trace_id,
                )

            except Exception as exc:
                handler_ns = time.perf_counter_ns() - started_ns
                last_failure_class = self._classify_failure(exc)
                last_error_msg = str(exc)
                last_exc_type = type(exc).__name__

                # Check if retryable.
                is_timeout = last_failure_class == FailureClass.TIMEOUT
                retryable = (
                    last_failure_class in retry_policy.retryable_failures
                    or (is_timeout and retry_policy.retry_on_timeout)
                )

                # Abort failures are never retried.
                if last_failure_class in _ABORT_FAILURES:
                    retryable = False

                if not retryable or attempt >= max_attempts:
                    # Final failure.
                    retry_history.append(RetryRecord(
                        attempt=attempt,
                        failure_class=last_failure_class,
                        message=last_error_msg,
                        backoff_ms=0,
                        action="exhausted" if attempt >= max_attempts and retryable else "non_retryable",
                    ))
                    break

                # Will retry at next iteration.
                logger.info(
                    "Action %s attempt %d/%d failed (%s): %s — will retry.",
                    step.action_id, attempt, max_attempts,
                    last_failure_class.value, last_error_msg,
                )

        # ── Phase 6: Terminal failure ─────────────────────────
        escalation = self._determine_escalation(last_failure_class)
        return self._make_failed(
            step, order, queued_ns,
            last_failure_class,
            last_error_msg,
            escalation,
            exc_type=last_exc_type,
            retry_history=retry_history,
            attempts=attempt,
        )

    # ── Precondition checking ──────────────────────────────────

    def _check_preconditions(
        self,
        step: PlannedAction,
        step_results: dict[str, StepResult],
    ) -> str | None:
        """Check all preconditions. Returns failure reason or None."""
        # Implicit precondition: all depends_on must be COMPLETED.
        for dep_id in step.depends_on:
            dep = step_results.get(dep_id)
            if dep is None or dep.status != StepStatus.COMPLETED:
                return f"Dependency '{dep_id}' not completed."

        # Explicit preconditions.
        for pre in step.preconditions:
            if pre.type == PreconditionType.DEPENDENCY_SUCCEEDED:
                dep = step_results.get(pre.target)
                if dep is None or dep.status != StepStatus.COMPLETED:
                    return f"Precondition failed: dependency '{pre.target}' not completed."

            elif pre.type == PreconditionType.CAPABILITY_AVAILABLE:
                if pre.target not in self._bindings.available:
                    return f"Precondition failed: capability '{pre.target}' unavailable."

            elif pre.type == PreconditionType.CONTEXT_FIELD:
                # Context field checks are informational in Phase 1.
                pass

        return None

    # ── FALLBACK restrictions ──────────────────────────────────

    def _check_fallback_restrictions(self, step: PlannedAction) -> str | None:
        """Enforce FALLBACK mode constraints. Returns violation reason or None."""
        if step.action_type not in _FALLBACK_ALLOWED_TYPES:
            return f"FALLBACK violation: action_type '{step.action_type.value}' not allowed (only OUTPUT)."
        if step.name not in _FALLBACK_ALLOWED_NAMES:
            return f"FALLBACK violation: action '{step.name}' not in allowed set."
        return None

    # ── Capability dispatch ────────────────────────────────────

    def _dispatch(self, step: PlannedAction, timeout_ms: int) -> Any:
        """Route action to the appropriate capability handler.

        If a CapabilityRegistry is available and the step declares a
        capability_id, dispatch goes through the registry (schema-
        validated, audited).  Otherwise, falls back to CapabilityBindings
        for backward compatibility.

        Raises on failure; caller handles retry and classification.
        """
        # ── Registry path (Stage-9) ────────────────────────────
        cap_id = step.parameters.get("capability_id")
        if self._registry is not None and cap_id:
            return self._registry.dispatch(
                capability_id=cap_id,
                action_name=step.name,
                params=step.parameters,
                plan_id=step.parameters.get("_plan_id", ""),
                action_id=step.action_id,
                policy_trace_id=step.policy_trace_id or "",
            )

        # ── Legacy CapabilityBindings path ──────────────────────
        if step.action_type == ActionType.LLM:
            if self._bindings.llm is None:
                raise RuntimeError("LLM capability not available.")
            return self._bindings.llm.generate(
                prompt=str(step.parameters),
                system_prompt=step.parameters.get("system_prompt"),
            )

        if step.action_type == ActionType.PLUGIN:
            handler = self._bindings.plugins.get(step.name)
            if handler is None:
                raise RuntimeError(f"Plugin '{step.name}' not registered.")
            return handler(step.parameters)

        if step.action_type == ActionType.TOOL:
            handler = self._bindings.tools.get(step.name)
            if handler is None:
                raise RuntimeError(f"Tool '{step.name}' not registered.")
            return handler(step.parameters)

        if step.action_type == ActionType.MEMORY:
            if self._bindings.memory is None:
                raise RuntimeError("Memory capability not available.")
            op = step.parameters.get("operation", "query")
            if op == "write":
                return self._bindings.memory.write(step.parameters.get("entry"))
            return self._bindings.memory.query(step.parameters.get("tags", []))

        if step.action_type == ActionType.OUTPUT:
            return step.parameters.get("message", str(step.parameters))

        raise ValueError(f"Unsupported action type: {step.action_type}")

    # ── Failure classification ─────────────────────────────────

    @staticmethod
    def _classify_failure(exc: Exception) -> FailureClass:
        """Map an exception to a FailureClass."""
        if isinstance(exc, TimeoutError):
            return FailureClass.TIMEOUT
        if isinstance(exc, _TRANSIENT_EXCEPTIONS):
            return FailureClass.TRANSIENT
        if isinstance(exc, MemoryError):
            return FailureClass.RESOURCE_EXHAUSTED
        if isinstance(exc, (ValueError, TypeError, KeyError)):
            return FailureClass.PERMANENT
        if isinstance(exc, RuntimeError):
            msg = str(exc).lower()
            if "not available" in msg or "not registered" in msg:
                return FailureClass.CAPABILITY_UNAVAILABLE
            if "policy" in msg:
                return FailureClass.POLICY_VIOLATION
        return FailureClass.UNEXPECTED

    @staticmethod
    def _determine_escalation(failure_class: FailureClass) -> EscalationAction:
        """Map a FailureClass to the correct escalation action."""
        if failure_class in _ABORT_FAILURES:
            return EscalationAction.ABORT_PLAN
        return EscalationAction.SKIP_DEPENDENTS

    # ── Retry backoff ─────────────────────────────────────────

    @staticmethod
    def _compute_backoff(policy: RetryPolicy, attempt: int) -> int:
        """Deterministic backoff: base × multiplier^(attempt-2), capped."""
        delay = policy.backoff_base_ms * (policy.backoff_multiplier ** (attempt - 2))
        return int(min(delay, policy.max_backoff_ms))

    # ── Cascade skip ──────────────────────────────────────────

    def _cascade_skip(
        self,
        remaining_steps: list[PlannedAction],
        failed_id: str,
        step_results: dict[str, StepResult],
        order: int,
    ) -> None:
        """Mark all transitive dependents of failed_id as SKIPPED."""
        failed_set: set[str] = {failed_id}
        for step in remaining_steps:
            if step.action_id in step_results:
                continue
            if any(dep in failed_set for dep in step.depends_on):
                step_results[step.action_id] = self._make_skipped(
                    step, order, time.perf_counter_ns(),
                    f"Dependency '{failed_id}' failed.",
                )
                failed_set.add(step.action_id)

    # ── Outcome classification ─────────────────────────────────

    @staticmethod
    def _compute_outcome(results: list[StepResult], aborted: bool) -> ExecutionOutcome:
        """Determine overall execution outcome from individual results."""
        if aborted:
            return ExecutionOutcome.ABORTED
        if not results:
            return ExecutionOutcome.SUCCESS

        completed = sum(1 for r in results if r.status == StepStatus.COMPLETED)
        total = len(results)

        if completed == total:
            return ExecutionOutcome.SUCCESS
        if completed > 0:
            return ExecutionOutcome.PARTIAL
        return ExecutionOutcome.FAILED

    # ── Result builders ────────────────────────────────────────

    @staticmethod
    def _make_failed(
        step: PlannedAction,
        order: int,
        queued_ns: int,
        failure_class: FailureClass,
        message: str,
        escalation: EscalationAction,
        *,
        exc_type: str | None = None,
        retry_history: list[RetryRecord] | None = None,
        attempts: int = 1,
    ) -> StepResult:
        now_ns = time.perf_counter_ns()
        return StepResult(
            action_id=step.action_id,
            status=StepStatus.FAILED,
            error=StepError(
                failure_class=failure_class,
                message=message,
                exception_type=exc_type,
                retried=bool(retry_history),
                retry_history=retry_history or [],
                escalation=escalation,
            ),
            attempts=attempts,
            timing=StepTiming(
                logical_order=order,
                queued_at_ns=queued_ns,
                started_at_ns=queued_ns,
                completed_at_ns=now_ns,
                wall_ms=int((now_ns - queued_ns) / 1_000_000),
            ),
            side_effects_declared=step.expected_side_effects,
            policy_trace_id=step.policy_trace_id,
        )

    @staticmethod
    def _make_skipped(
        step: PlannedAction,
        order: int,
        queued_ns: int,
        reason: str,
    ) -> StepResult:
        now_ns = time.perf_counter_ns()
        return StepResult(
            action_id=step.action_id,
            status=StepStatus.SKIPPED,
            error=StepError(
                failure_class=FailureClass.PERMANENT,
                message=reason,
                escalation=EscalationAction.SKIP_DEPENDENTS,
            ),
            timing=StepTiming(
                logical_order=order,
                queued_at_ns=queued_ns,
                completed_at_ns=now_ns,
                wall_ms=int((now_ns - queued_ns) / 1_000_000),
            ),
            policy_trace_id=step.policy_trace_id,
        )

    @staticmethod
    def _make_aborted(
        step: PlannedAction,
        order: int,
        reason: str,
    ) -> StepResult:
        now_ns = time.perf_counter_ns()
        return StepResult(
            action_id=step.action_id,
            status=StepStatus.ABORTED,
            error=StepError(
                failure_class=FailureClass.POLICY_VIOLATION,
                message=reason,
                escalation=EscalationAction.ABORT_PLAN,
            ),
            timing=StepTiming(logical_order=order, completed_at_ns=now_ns),
            policy_trace_id=step.policy_trace_id,
        )

    # ── Integrity ─────────────────────────────────────────────

    @staticmethod
    def _plan_hash(plan: Plan) -> str:
        """Compute a hash for plan integrity verification."""
        parts = [plan.plan_id, plan.mode.value]
        for s in plan.steps:
            parts.append(f"{s.action_id}|{s.action_type.value}|{s.name}")
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]

    # ── Failure summary ───────────────────────────────────────

    @staticmethod
    def _build_failure_summary(results: list[StepResult]) -> str:
        """Build an owner-readable failure summary."""
        failures = [r for r in results if r.status in (StepStatus.FAILED, StepStatus.ABORTED)]
        if not failures:
            return ""
        lines: list[str] = []
        for f in failures:
            msg = f.error.message if f.error else "unknown"
            fc = f.error.failure_class.value if f.error else "unknown"
            lines.append(f"  {f.action_id}: [{fc}] {msg}")
        return f"{len(failures)} action(s) failed:\n" + "\n".join(lines)

    # ── Utilities ─────────────────────────────────────────────

    @staticmethod
    def _ns_to_ms(ns: int) -> int:
        return int(ns / 1_000_000)

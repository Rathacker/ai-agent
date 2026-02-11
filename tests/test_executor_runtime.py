# tests/test_executor_runtime.py
"""Comprehensive tests for the Executor Runtime.

Covers:
- Step lifecycle (COMPLETED, FAILED, SKIPPED, ABORTED)
- Failure classification (7 FailureClass types)
- Deterministic retry/backoff
- Precondition checking (dependency, capability)
- FALLBACK restrictions
- Cascade skip on failure
- Outcome classification (SUCCESS, PARTIAL, FAILED, ABORTED)
- Trace hash determinism
- Plan integrity
- Legacy backward compatibility
"""
from __future__ import annotations

import pytest

from agent.core.executor import CapabilityBindings, Executor
from agent.models.plan import (
    ActionType,
    EscalationAction,
    ExecutionConfig,
    ExecutionOutcome,
    ExecutionTrace,
    FailureClass,
    Plan,
    PlannedAction,
    PlanningMode,
    Precondition,
    PreconditionType,
    RetryPolicy,
    StepResult,
    StepStatus,
)


# ── Helpers ───────────────────────────────────────────────────


def _make_step(
    action_id: str = "step-1",
    action_type: ActionType = ActionType.OUTPUT,
    name: str = "clarify",
    params: dict | None = None,
    depends_on: list[str] | None = None,
    retry_policy: RetryPolicy | None = None,
    preconditions: list[Precondition] | None = None,
    policy_trace_id: str = "pt-1",
    **kwargs,
) -> PlannedAction:
    return PlannedAction(
        action_id=action_id,
        action_type=action_type,
        name=name,
        parameters=params or {"message": "hello"},
        depends_on=depends_on or [],
        retry_policy=retry_policy or RetryPolicy(),
        preconditions=preconditions or [],
        policy_trace_id=policy_trace_id,
        **kwargs,
    )


def _make_plan(steps: list[PlannedAction] | None = None, mode: PlanningMode = PlanningMode.LINEAR) -> Plan:
    return Plan(
        plan_id="plan-test",
        mode=mode,
        steps=[_make_step()] if steps is None else steps,
    )


def _make_config(**overrides) -> ExecutionConfig:
    defaults = {
        "plan_timeout_ms": 30_000,
        "default_action_timeout_ms": 10_000,
        "max_retries_per_cycle": 10,
        "session_id": "sess-1",
        "cycle_id": 1,
    }
    defaults.update(overrides)
    return ExecutionConfig(**defaults)


def _make_executor(bindings: CapabilityBindings | None = None, config: ExecutionConfig | None = None) -> Executor:
    return Executor(
        config=config or _make_config(),
        bindings=bindings or CapabilityBindings(),
    )


# ── SUCCESS: basic OUTPUT action ──────────────────────────────


class TestBasicExecution:
    def test_single_output_step_succeeds(self):
        executor = _make_executor()
        plan = _make_plan([_make_step()])

        trace = executor.execute(plan)

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert len(trace.results) == 1
        assert trace.results[0].status == StepStatus.COMPLETED
        assert trace.results[0].output == "hello"
        assert trace.actions_completed == 1
        assert trace.actions_failed == 0
        assert trace.actions_skipped == 0

    def test_multiple_steps_all_succeed(self):
        steps = [
            _make_step(action_id="s1", params={"message": "one"}),
            _make_step(action_id="s2", params={"message": "two"}),
            _make_step(action_id="s3", params={"message": "three"}),
        ]
        trace = _make_executor().execute(_make_plan(steps))

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert trace.actions_completed == 3
        assert [r.output for r in trace.results] == ["one", "two", "three"]

    def test_empty_plan_succeeds(self):
        trace = _make_executor().execute(_make_plan([]))

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert len(trace.results) == 0
        assert trace.actions_completed == 0

    def test_legacy_has_errors_property(self):
        trace = _make_executor().execute(_make_plan([_make_step()]))
        assert trace.has_errors is False

    def test_step_result_legacy_properties(self):
        trace = _make_executor().execute(_make_plan([_make_step()]))
        result = trace.results[0]
        assert result.success is True
        assert result.duration_ms >= 0


# ── FAILURE: dispatch errors ──────────────────────────────────


class TestFailureClassification:
    def test_capability_unavailable_tool(self):
        """Tool not registered → CAPABILITY_UNAVAILABLE → SKIP_DEPENDENTS."""
        step = _make_step(action_type=ActionType.TOOL, name="nonexistent_tool")
        trace = _make_executor().execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.FAILED
        assert trace.results[0].status == StepStatus.FAILED
        err = trace.results[0].error
        assert err is not None
        assert err.failure_class == FailureClass.CAPABILITY_UNAVAILABLE
        assert err.escalation == EscalationAction.SKIP_DEPENDENTS

    def test_capability_unavailable_llm(self):
        """LLM not bound → CAPABILITY_UNAVAILABLE."""
        step = _make_step(action_type=ActionType.LLM, name="generate")
        trace = _make_executor().execute(_make_plan([step]))

        assert trace.results[0].error.failure_class == FailureClass.CAPABILITY_UNAVAILABLE

    def test_permanent_failure_in_tool(self):
        """ValueError from handler → PERMANENT."""
        def bad_tool(params):
            raise ValueError("bad input")

        bindings = CapabilityBindings(tools={"failing": bad_tool})
        step = _make_step(action_type=ActionType.TOOL, name="failing")
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.results[0].error.failure_class == FailureClass.PERMANENT

    def test_transient_failure_in_tool(self):
        """ConnectionError from handler → TRANSIENT."""
        call_count = 0

        def flaky_tool(params):
            nonlocal call_count
            call_count += 1
            raise ConnectionError("network down")

        bindings = CapabilityBindings(tools={"flaky": flaky_tool})
        step = _make_step(
            action_type=ActionType.TOOL, name="flaky",
            retry_policy=RetryPolicy(max_attempts=1),  # No retry to keep test fast
        )
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.results[0].error.failure_class == FailureClass.TRANSIENT

    def test_unexpected_failure(self):
        """Generic Exception → UNEXPECTED."""
        def weird_tool(params):
            raise Exception("something weird")

        bindings = CapabilityBindings(tools={"weird": weird_tool})
        step = _make_step(action_type=ActionType.TOOL, name="weird")
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.results[0].error.failure_class == FailureClass.UNEXPECTED

    def test_resource_exhausted_aborts_plan(self):
        """MemoryError → RESOURCE_EXHAUSTED → ABORT_PLAN."""
        def oom_tool(params):
            raise MemoryError("out of memory")

        bindings = CapabilityBindings(tools={"oom": oom_tool})
        step = _make_step(action_type=ActionType.TOOL, name="oom")
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.ABORTED
        assert trace.results[0].error.failure_class == FailureClass.RESOURCE_EXHAUSTED
        assert trace.results[0].error.escalation == EscalationAction.ABORT_PLAN


# ── RETRY: deterministic backoff ──────────────────────────────


class TestRetry:
    def test_retry_succeeds_on_second_attempt(self):
        call_count = 0

        def eventually_works(params):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ConnectionError("temporary failure")
            return "success"

        bindings = CapabilityBindings(tools={"flaky": eventually_works})
        step = _make_step(
            action_type=ActionType.TOOL, name="flaky",
            retry_policy=RetryPolicy(
                max_attempts=3,
                retryable_failures=[FailureClass.TRANSIENT],
                backoff_base_ms=0,  # No delay in tests
            ),
        )
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert trace.results[0].status == StepStatus.COMPLETED
        assert trace.results[0].attempts == 2
        assert call_count == 2

    def test_retry_exhaustion(self):
        """All attempts fail → FAILED with retry history."""
        def always_fails(params):
            raise ConnectionError("always down")

        bindings = CapabilityBindings(tools={"bad": always_fails})
        step = _make_step(
            action_type=ActionType.TOOL, name="bad",
            retry_policy=RetryPolicy(
                max_attempts=3,
                retryable_failures=[FailureClass.TRANSIENT],
                backoff_base_ms=0,
            ),
        )
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.FAILED
        r = trace.results[0]
        assert r.status == StepStatus.FAILED
        assert r.attempts == 3
        assert r.error.retried is True
        assert len(r.error.retry_history) == 3  # 1 initial + 2 retries

    def test_non_retryable_failure_not_retried(self):
        """Permanent failures skip retry even with retry policy."""
        call_count = 0

        def bad_params(params):
            nonlocal call_count
            call_count += 1
            raise ValueError("wrong input")

        bindings = CapabilityBindings(tools={"bad": bad_params})
        step = _make_step(
            action_type=ActionType.TOOL, name="bad",
            retry_policy=RetryPolicy(
                max_attempts=5,
                retryable_failures=[FailureClass.TRANSIENT],
            ),
        )
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan([step]))

        assert call_count == 1  # No retries
        assert trace.results[0].attempts == 1

    def test_deterministic_backoff_formula(self):
        """Verify backoff: base × multiplier^(attempt-2)."""
        policy = RetryPolicy(backoff_base_ms=500, backoff_multiplier=2.0, max_backoff_ms=8000)
        # Attempt 2 → 500 × 2^0 = 500
        assert Executor._compute_backoff(policy, 2) == 500
        # Attempt 3 → 500 × 2^1 = 1000
        assert Executor._compute_backoff(policy, 3) == 1000
        # Attempt 4 → 500 × 2^2 = 2000
        assert Executor._compute_backoff(policy, 4) == 2000
        # Attempt 6 → 500 × 2^4 = 8000 (capped)
        assert Executor._compute_backoff(policy, 6) == 8000
        # Attempt 7 → still capped at 8000
        assert Executor._compute_backoff(policy, 7) == 8000


# ── PRECONDITIONS ─────────────────────────────────────────────


class TestPreconditions:
    def test_dependency_succeeded(self):
        """Step with depends_on skipped when dependency fails."""
        def fails(p):
            raise ValueError("nope")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
            _make_step(action_id="s2", depends_on=["s1"]),
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))

        assert trace.results[0].status == StepStatus.FAILED
        assert trace.results[1].status == StepStatus.SKIPPED

    def test_capability_available_precondition(self):
        """Explicit capability precondition fails → SKIPPED."""
        step = _make_step(
            action_id="s1",
            preconditions=[
                Precondition(type=PreconditionType.CAPABILITY_AVAILABLE, target="nonexistent_cap"),
            ],
        )
        trace = _make_executor().execute(_make_plan([step]))

        assert trace.results[0].status == StepStatus.SKIPPED

    def test_dependency_precondition_passes(self):
        """Two sequential steps both succeed when dependency is met."""
        steps = [
            _make_step(action_id="s1", params={"message": "first"}),
            _make_step(action_id="s2", depends_on=["s1"], params={"message": "second"}),
        ]
        trace = _make_executor().execute(_make_plan(steps))

        assert trace.outcome == ExecutionOutcome.SUCCESS
        assert all(r.status == StepStatus.COMPLETED for r in trace.results)


# ── FALLBACK RESTRICTIONS ──────────────────────────────────────


class TestFallback:
    def test_fallback_allows_output(self):
        """OUTPUT/clarify is allowed in FALLBACK mode."""
        step = _make_step(action_type=ActionType.OUTPUT, name="clarify")
        config = _make_config(is_fallback=True)
        trace = Executor(config=config, bindings=CapabilityBindings()).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.SUCCESS

    def test_fallback_blocks_tool(self):
        """TOOL actions are blocked in FALLBACK → POLICY_VIOLATION → ABORT."""
        step = _make_step(action_type=ActionType.TOOL, name="some_tool")
        config = _make_config(is_fallback=True)
        bindings = CapabilityBindings(tools={"some_tool": lambda p: "ok"})
        trace = Executor(config=config, bindings=bindings).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.ABORTED
        assert trace.results[0].error.failure_class == FailureClass.POLICY_VIOLATION

    def test_fallback_blocks_llm(self):
        """LLM actions are blocked in FALLBACK."""
        step = _make_step(action_type=ActionType.LLM, name="generate")
        config = _make_config(is_fallback=True)
        trace = Executor(config=config, bindings=CapabilityBindings()).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.ABORTED
        assert trace.results[0].error.failure_class == FailureClass.POLICY_VIOLATION

    def test_fallback_blocks_disallowed_output_name(self):
        """OUTPUT actions with non-approved names are blocked in FALLBACK."""
        step = _make_step(action_type=ActionType.OUTPUT, name="custom_output")
        config = _make_config(is_fallback=True)
        trace = Executor(config=config, bindings=CapabilityBindings()).execute(_make_plan([step]))

        assert trace.outcome == ExecutionOutcome.ABORTED


# ── CASCADE SKIP ──────────────────────────────────────────────


class TestCascadeSkip:
    def test_transitive_cascade(self):
        """Failure in s1 → s2 (depends s1) skipped → s3 (depends s2) skipped."""
        def fails(p):
            raise ValueError("fail")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
            _make_step(action_id="s2", depends_on=["s1"]),
            _make_step(action_id="s3", depends_on=["s2"]),
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))

        assert trace.results[0].status == StepStatus.FAILED
        assert trace.results[1].status == StepStatus.SKIPPED
        assert trace.results[2].status == StepStatus.SKIPPED

    def test_independent_step_continues_after_failure(self):
        """s2 has no dependency on s1, so it executes even if s1 fails."""
        def fails(p):
            raise ValueError("fail")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
            _make_step(action_id="s2"),  # No depends_on
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))

        assert trace.outcome == ExecutionOutcome.PARTIAL
        assert trace.results[0].status == StepStatus.FAILED
        assert trace.results[1].status == StepStatus.COMPLETED


# ── OUTCOME CLASSIFICATION ────────────────────────────────────


class TestOutcomeClassification:
    def test_all_completed_is_success(self):
        steps = [_make_step(action_id="s1"), _make_step(action_id="s2")]
        trace = _make_executor().execute(_make_plan(steps))
        assert trace.outcome == ExecutionOutcome.SUCCESS

    def test_mixed_is_partial(self):
        def fails(p):
            raise ValueError("fail")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
            _make_step(action_id="s2"),
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))
        assert trace.outcome == ExecutionOutcome.PARTIAL

    def test_all_failed_is_failed(self):
        def fails(p):
            raise ValueError("fail")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))
        assert trace.outcome == ExecutionOutcome.FAILED

    def test_abort_on_policy_violation(self):
        def policy_fail(p):
            raise MemoryError("oom")

        bindings = CapabilityBindings(tools={"t": policy_fail})
        steps = [
            _make_step(action_id="s1", action_type=ActionType.TOOL, name="t"),
            _make_step(action_id="s2"),
        ]
        trace = Executor(config=_make_config(), bindings=bindings).execute(_make_plan(steps))
        assert trace.outcome == ExecutionOutcome.ABORTED
        # s2 should be aborted
        assert trace.results[1].status == StepStatus.ABORTED


# ── TRACE HASH ────────────────────────────────────────────────


class TestTraceHash:
    def test_deterministic_hash(self):
        """Same plan → same trace hash."""
        executor = _make_executor()
        plan = _make_plan([_make_step()])
        t1 = executor.execute(plan)
        t2 = executor.execute(plan)

        assert t1.trace_hash == t2.trace_hash
        assert len(t1.trace_hash) == 16  # 16-char hex

    def test_different_outcomes_different_hash(self):
        """Failure vs success → different hash."""
        executor = _make_executor()
        plan_ok = _make_plan([_make_step()])
        plan_fail = _make_plan([_make_step(action_type=ActionType.TOOL, name="missing")])

        t_ok = executor.execute(plan_ok)
        t_fail = executor.execute(plan_fail)

        assert t_ok.trace_hash != t_fail.trace_hash

    def test_compute_hash_static(self):
        """Verify static hash computation."""
        r1 = StepResult(action_id="a", status=StepStatus.COMPLETED)
        h = ExecutionTrace.compute_hash("plan-1", PlanningMode.LINEAR, [r1], ExecutionOutcome.SUCCESS)
        assert isinstance(h, str)
        assert len(h) == 16


# ── FAILURE SUMMARY ───────────────────────────────────────────


class TestFailureSummary:
    def test_failure_summary_populated(self):
        def fails(p):
            raise ValueError("bad")

        bindings = CapabilityBindings(tools={"t": fails})
        trace = Executor(config=_make_config(), bindings=bindings).execute(
            _make_plan([_make_step(action_id="s1", action_type=ActionType.TOOL, name="t")])
        )
        assert "s1" in trace.failure_summary
        assert "bad" in trace.failure_summary

    def test_no_failure_summary_on_success(self):
        trace = _make_executor().execute(_make_plan([_make_step()]))
        assert trace.failure_summary == ""


# ── DOWNGRADE THRESHOLD ──────────────────────────────────────


class TestDowngradeThreshold:
    def test_multiple_failures_trigger_downgrade(self):
        """3 failures → downgrade_triggered = true."""
        def fails(p):
            raise ValueError("fail")

        bindings = CapabilityBindings(tools={"t": fails})
        steps = [
            _make_step(action_id=f"s{i}", action_type=ActionType.TOOL, name="t")
            for i in range(4)
        ]
        config = _make_config(max_failed_steps_before_downgrade=3)
        trace = Executor(config=config, bindings=bindings).execute(_make_plan(steps))

        assert trace.downgrade_triggered is True
        # 4th step should be aborted since threshold was reached at 3
        assert trace.results[3].status == StepStatus.ABORTED


# ── TIMING ────────────────────────────────────────────────────


class TestTiming:
    def test_step_timing_populated(self):
        trace = _make_executor().execute(_make_plan([_make_step()]))
        t = trace.results[0].timing
        assert t.logical_order == 0
        assert t.wall_ms >= 0
        assert t.queued_at_ns > 0
        assert t.started_at_ns > 0
        assert t.completed_at_ns >= t.started_at_ns

    def test_trace_aggregates(self):
        steps = [_make_step(action_id="s1"), _make_step(action_id="s2")]
        trace = _make_executor().execute(_make_plan(steps))
        assert trace.total_wall_ms >= 0
        assert trace.total_handler_ms >= 0


# ── CAPABILITY BINDINGS ───────────────────────────────────────


class TestCapabilityBindings:
    def test_available_set(self):
        b = CapabilityBindings(
            tools={"search": lambda p: None},
            plugins={"weather": lambda p: None},
        )
        assert "search" in b.available
        assert "weather" in b.available
        assert "llm" not in b.available

    def test_available_with_llm(self):
        class FakeLLM:
            def generate(self, **kw): return ""
            def is_available(self): return True

        b = CapabilityBindings(llm=FakeLLM())
        assert "llm" in b.available

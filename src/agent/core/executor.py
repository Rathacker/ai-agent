# src/agent/core/executor.py
"""Executor — dispatches planned actions through the policy gate.

Each action is individually policy-checked before dispatch.
Supports tool, LLM, and plugin action types.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from agent.models.plan import (
    ActionResult,
    ActionType,
    ExecutionTrace,
    Plan,
    PlannedAction,
)
from agent.models.policy import PolicyVerdict
from agent.ports.llm_port import LLMPort
from agent.core.policy import PolicyEngine

logger = logging.getLogger(__name__)


class Executor:
    """Runs a Plan step-by-step with per-action policy enforcement.

    Unknown action types are logged and skipped (graceful degradation).
    """

    def __init__(
        self,
        llm: LLMPort,
        policy: PolicyEngine,
        plugin_actions: dict[str, Any] | None = None,
    ) -> None:
        self._llm = llm
        self._policy = policy
        self._plugin_actions: dict[str, Any] = plugin_actions or {}

    def execute(self, plan: Plan) -> ExecutionTrace:
        """Execute every step in the plan; return a complete trace."""
        results: list[ActionResult] = []
        has_errors = False

        for step in plan.steps:
            result = self._execute_step(step)
            results.append(result)
            if not result.success:
                has_errors = True

        trace = ExecutionTrace(
            plan_id=plan.plan_id,
            results=results,
            has_errors=has_errors,
        )
        logger.info(
            "Execution complete for plan %s — %d actions, errors=%s.",
            plan.plan_id,
            len(results),
            has_errors,
        )
        return trace

    # ── Private ─────────────────────────────────────────────────

    def _execute_step(self, step: PlannedAction) -> ActionResult:
        """Execute a single planned action with policy check."""
        t0 = time.perf_counter_ns()

        # Per-action policy gate.
        decision = self._policy.evaluate_action(
            step.action_type.value, step.name
        )
        if decision.verdict == PolicyVerdict.DENIED:
            return ActionResult(
                action_id=step.action_id,
                success=False,
                error=f"Policy denied: {decision.reason}",
                duration_ms=self._elapsed_ms(t0),
            )
        if decision.verdict == PolicyVerdict.REQUIRES_CONFIRMATION:
            # Phase 1: treat unconfirmed as denied.
            # Future: async owner confirmation flow.
            return ActionResult(
                action_id=step.action_id,
                success=False,
                error=f"Requires owner confirmation: {decision.reason}",
                duration_ms=self._elapsed_ms(t0),
            )

        try:
            output = self._dispatch(step)
            return ActionResult(
                action_id=step.action_id,
                success=True,
                output=output,
                duration_ms=self._elapsed_ms(t0),
            )
        except Exception as exc:
            logger.exception("Action %s failed.", step.action_id)
            return ActionResult(
                action_id=step.action_id,
                success=False,
                error=str(exc),
                duration_ms=self._elapsed_ms(t0),
            )

    def _dispatch(self, step: PlannedAction) -> Any:
        """Route action to the appropriate handler."""
        if step.action_type == ActionType.LLM:
            return self._llm.generate(
                prompt=str(step.parameters),
                system_prompt=step.parameters.get("system_prompt"),
            )
        if step.action_type == ActionType.PLUGIN:
            handler = self._plugin_actions.get(step.name)
            if handler is None:
                raise ValueError(f"Unknown plugin action: {step.name}")
            return handler(step.parameters)
        # TOOL, MEMORY, OUTPUT — extend as needed.
        raise ValueError(f"Unsupported action type: {step.action_type}")

    @staticmethod
    def _elapsed_ms(start_ns: int) -> int:
        return int((time.perf_counter_ns() - start_ns) / 1_000_000)

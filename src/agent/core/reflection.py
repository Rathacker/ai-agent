# src/agent/core/reflection.py
"""Reflector — forward-only post-execution analysis.

Reads the completed ExecutionTrace; never mutates it.
Produces a ReflectionRecord (structured data, not prose).
"""
from __future__ import annotations

import logging

from agent.config.settings import AgentSettings
from agent.models.plan import ExecutionTrace
from agent.models.reflection import (
    CorrectionItem,
    ReflectionOutcome,
    ReflectionRecord,
    ReflectionTrigger,
)

logger = logging.getLogger(__name__)


class Reflector:
    """Analyses a completed execution trace and produces structured feedback.

    Properties:
    - Forward-only: reads the trace, never re-executes.
    - Depth-limited: controlled by ``max_reflection_depth`` in settings.
    - Output is data, not prose.
    """

    def __init__(self, settings: AgentSettings) -> None:
        self._max_depth = settings.max_reflection_depth

    def reflect(
        self,
        trace: ExecutionTrace,
        cycle_id: int,
        trigger: ReflectionTrigger = ReflectionTrigger.POST_EXECUTION,
        depth: int = 0,
    ) -> ReflectionRecord:
        """Analyse the trace and return a ReflectionRecord.

        Args:
            trace: The completed execution trace to analyse.
            cycle_id: Current pipeline cycle number.
            trigger: What caused this reflection.
            depth: Current reflection depth (0 = first pass).

        Returns:
            Structured reflection output.
        """
        if depth >= self._max_depth:
            logger.debug(
                "Reflection depth %d reached max %d; returning shallow result.",
                depth,
                self._max_depth,
            )
            return ReflectionRecord(
                cycle_id=cycle_id,
                trigger=trigger,
                trace_summary="Reflection depth limit reached.",
                outcome=ReflectionOutcome.PARTIAL,
                confidence_delta=0.0,
            )

        outcome = self._determine_outcome(trace)
        corrections = self._identify_corrections(trace)
        confidence_delta = self._compute_confidence_delta(outcome, corrections)

        succeeded = sum(1 for r in trace.results if r.success)
        failed = sum(1 for r in trace.results if not r.success)

        record = ReflectionRecord(
            cycle_id=cycle_id,
            trigger=trigger,
            trace_summary=(
                f"{len(trace.results)} action(s): "
                f"{succeeded} succeeded, {failed} failed."
            ),
            outcome=outcome,
            corrections=corrections,
            confidence_delta=confidence_delta,
        )

        logger.info(
            "Reflection [cycle=%d, depth=%d]: outcome=%s, corrections=%d, Δconf=%.3f",
            cycle_id,
            depth,
            outcome.value,
            len(corrections),
            confidence_delta,
        )
        return record

    # ── Private ─────────────────────────────────────────────────

    @staticmethod
    def _determine_outcome(trace: ExecutionTrace) -> ReflectionOutcome:
        if not trace.results:
            return ReflectionOutcome.FAILURE
        all_ok = all(r.success for r in trace.results)
        any_ok = any(r.success for r in trace.results)
        if all_ok:
            return ReflectionOutcome.SUCCESS
        if any_ok:
            return ReflectionOutcome.PARTIAL
        return ReflectionOutcome.FAILURE

    @staticmethod
    def _identify_corrections(trace: ExecutionTrace) -> list[CorrectionItem]:
        """Identify actionable corrections from failed actions."""
        corrections: list[CorrectionItem] = []
        for result in trace.results:
            if not result.success and result.error:
                corrections.append(
                    CorrectionItem(
                        target=result.action_id,
                        old_value="attempted",
                        new_value="failed",
                        reason=result.error,
                    )
                )
        return corrections

    @staticmethod
    def _compute_confidence_delta(
        outcome: ReflectionOutcome,
        corrections: list[CorrectionItem],
    ) -> float:
        """Compute confidence adjustment based on outcome.

        Conservative:
        - Full success: small positive bump.
        - Partial: small negative.
        - Failure: larger negative, scaled by correction count.
        """
        if outcome == ReflectionOutcome.SUCCESS:
            return 0.05
        if outcome == ReflectionOutcome.PARTIAL:
            return -0.05
        # Failure — scale by number of corrections.
        return round(-0.1 - 0.02 * len(corrections), 4)

# src/agent/core/orchestrator.py
"""Orchestrator — owns the 9-step deterministic pipeline.

Steps: Input → Intent → Context → PolicyGate → Plan → Execute
       → Reflect → StateUpdate → Output.

Every transition emits an AuditEvent.
The orchestrator never imports adapters or plugins directly;
it receives ports via constructor injection.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from agent.config.settings import AgentSettings
from agent.core.executor import Executor
from agent.core.intent import IntentClassifier
from agent.core.planner import Planner, PlanningContext
from agent.core.policy import PolicyEngine
from agent.core.reflection import Reflector
from agent.models.audit import AuditEvent, AuditSeverity
from agent.models.plan import ExecutionTrace
from agent.models.policy import PolicyVerdict
from agent.models.reflection import ReflectionTrigger
from agent.models.state import AgentState, SelfModel
from agent.ports.input_port import RawInput
from agent.ports.memory_port import MemoryPort
from agent.ports.output_port import AgentResponse, OutputPort

logger = logging.getLogger(__name__)


class Orchestrator:
    """The deterministic kernel.  Drives each pipeline cycle.

    Invariants:
    - Pipeline order is fixed; stages are never re-ordered.
    - All state is in ``AgentState``; no hidden side-channels.
    - Every transition emits an ``AuditEvent``.
    """

    def __init__(
        self,
        state: AgentState,
        self_model: SelfModel,
        settings: AgentSettings,
        intent_classifier: IntentClassifier,
        planner: Planner,
        executor: Executor,
        reflector: Reflector,
        policy: PolicyEngine,
        memory: MemoryPort | None,
        output: OutputPort,
    ) -> None:
        self._state = state
        self._self_model = self_model
        self._settings = settings
        self._classifier = intent_classifier
        self._planner = planner
        self._executor = executor
        self._reflector = reflector
        self._policy = policy
        self._memory = memory
        self._output = output
        self._audit_log: list[AuditEvent] = []

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def self_model(self) -> SelfModel:
        return self._self_model

    @property
    def audit_log(self) -> list[AuditEvent]:
        return list(self._audit_log)

    # ── Public API ──────────────────────────────────────────────

    def run_cycle(self, raw_input: RawInput) -> AgentResponse:
        """Run one complete pipeline cycle from input to output.

        Returns the AgentResponse delivered to the owner.
        """
        cycle_id = self._state.cycle_count

        # Step 1: Input reception (already received as argument).
        self._emit_audit("input_reception", "receive", {"text": raw_input.text[:200]})

        # Step 2: Intent resolution.
        t0 = time.perf_counter_ns()
        intent_result = self._classifier.classify(raw_input.text)
        self._state.current_intent = intent_result
        self._emit_audit(
            "intent_resolution",
            "classify",
            {"text_len": len(raw_input.text)},
            {"intent": intent_result.intent, "confidence": intent_result.confidence},
            duration_ms=self._elapsed_ms(t0),
        )

        # Step 3: Context assembly.
        t0 = time.perf_counter_ns()
        working_memory = self._assemble_context(intent_result.intent)
        self._state.working_memory = working_memory
        self._emit_audit(
            "context_assembly",
            "assemble",
            {"tags": [intent_result.intent]},
            {"memory_entries": len(working_memory)},
            duration_ms=self._elapsed_ms(t0),
        )

        # Step 4: Policy gate (pre-plan).
        t0 = time.perf_counter_ns()
        policy_decision = self._policy.evaluate_intent(intent_result)
        self._emit_audit(
            "policy_gate",
            policy_decision.verdict.value,
            {"intent": intent_result.intent},
            {"verdict": policy_decision.verdict.value, "reason": policy_decision.reason},
            duration_ms=self._elapsed_ms(t0),
        )

        if policy_decision.verdict == PolicyVerdict.DENIED:
            response = AgentResponse(
                content=f"Action denied: {policy_decision.reason}",
                confidence=intent_result.confidence,
            )
            self._state.next_cycle()
            self._output.deliver(response)
            return response

        # Step 5: Planning.
        t0 = time.perf_counter_ns()
        ctx = PlanningContext(
            intent=intent_result,
            working_memory=working_memory,
            capabilities=[c.name for c in self._self_model.capabilities],
            policy_decision=policy_decision,
        )
        plan = self._planner.create_plan(ctx)
        self._state.active_plan = plan
        self._emit_audit(
            "planning",
            "create_plan",
            {"intent": intent_result.intent},
            {"plan_id": plan.plan_id, "steps": len(plan.steps)},
            duration_ms=self._elapsed_ms(t0),
        )

        # Step 6: Execution.
        t0 = time.perf_counter_ns()
        trace = self._executor.execute(plan)
        self._emit_audit(
            "execution",
            "execute_plan",
            {"plan_id": plan.plan_id},
            {"has_errors": trace.has_errors, "actions": len(trace.results)},
            duration_ms=self._elapsed_ms(t0),
        )

        # Retry on error (within budget).
        retries = 0
        while trace.has_errors and retries < self._settings.max_retries_per_cycle:
            retries += 1
            logger.info("Retry %d/%d for plan %s.", retries, self._settings.max_retries_per_cycle, plan.plan_id)
            self._emit_audit("execution", "retry", {"retry": retries}, severity=AuditSeverity.WARN)
            trace = self._executor.execute(plan)

        # Step 7: Reflection.
        t0 = time.perf_counter_ns()
        trigger = (
            ReflectionTrigger.ERROR if trace.has_errors else ReflectionTrigger.POST_EXECUTION
        )
        reflection = self._reflector.reflect(trace, cycle_id, trigger)
        self._state.last_reflection = reflection
        self._emit_audit(
            "reflection",
            "reflect",
            {"trigger": trigger.value},
            {"outcome": reflection.outcome.value, "corrections": len(reflection.corrections)},
            duration_ms=self._elapsed_ms(t0),
        )

        # Step 8: State update.
        self._self_model.push_confidence(
            max(0.0, min(1.0, intent_result.confidence + reflection.confidence_delta)),
            window_size=self._settings.confidence_window_size,
        )
        self._state.next_cycle()
        self._emit_audit("state_update", "advance_cycle", outputs={"cycle": self._state.cycle_count})

        # Step 9: Output delivery.
        content = self._extract_output(trace)
        response = AgentResponse(
            content=content,
            metadata={"plan_id": plan.plan_id, "outcome": reflection.outcome.value},
            confidence=max(0.0, min(1.0, intent_result.confidence + reflection.confidence_delta)),
        )
        self._output.deliver(response)
        self._emit_audit("output_delivery", "deliver", outputs={"content_len": len(content)})

        return response

    # ── Private ─────────────────────────────────────────────────

    def _assemble_context(self, intent: str) -> list:
        """Query long-term memory for relevant context."""
        if self._memory is None or not self._memory.is_available():
            return []
        try:
            return self._memory.query(tags=[intent], limit=10)
        except Exception:
            logger.warning("Memory query failed; proceeding without context.", exc_info=True)
            return []

    @staticmethod
    def _extract_output(trace: ExecutionTrace) -> str:
        """Extract human-readable output from the execution trace."""
        parts: list[str] = []
        for result in trace.results:
            if result.success and result.output is not None:
                parts.append(str(result.output))
            elif not result.success:
                parts.append(f"[Error] {result.error}")
        return "\n".join(parts) if parts else "No output produced."

    def _emit_audit(
        self,
        step: str,
        action: str,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        *,
        rationale: str | None = None,
        severity: AuditSeverity = AuditSeverity.INFO,
        duration_ms: int = 0,
    ) -> None:
        event = AuditEvent(
            session_id=self._state.session_id,
            cycle_id=self._state.cycle_count,
            step=step,
            action=action,
            inputs=inputs or {},
            outputs=outputs or {},
            rationale=rationale,
            severity=severity,
            duration_ms=duration_ms,
        )
        self._audit_log.append(event)
        logger.debug("Audit: [%s] %s", step, action)

    @staticmethod
    def _elapsed_ms(start_ns: int) -> int:
        return int((time.perf_counter_ns() - start_ns) / 1_000_000)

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

from agent.core.tool_selector import ToolSelector
from agent.config.settings import AgentSettings
from agent.core.executor import Executor
from agent.core.intent import IntentClassifier
from agent.core.planner import Planner, PlanningContext
from agent.core.policy import ExecutionContext
from agent.core.policy import PolicyEngine
from agent.core.reflection import Reflector
from agent.models.audit import AuditEvent, AuditSeverity
from agent.models.plan import (
    ActionType, ExecutionConfig, ExecutionOutcome, ExecutionTrace,
    Plan, PlannedAction, PlanningMode, RiskLevel, StepSource,
)
from agent.models.policy import PolicyVerdict
from agent.models.reflection import ReflectionTrigger
from agent.models.state import AgentState, SelfModel, ConversationTurn
from agent.ports.input_port import RawInput
from agent.models.memory_entry import MemoryEntry, MemorySource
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
        tool_selector: ToolSelector | None = None,
        tool_capability_map: dict[str, str] | None = None,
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
        self._tool_selector = tool_selector
        # Maps tool action names to capability IDs for registry dispatch.
        self._tool_cap_map = tool_capability_map or {}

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

        # Build planning context (needed for both tool dispatch and planner).
        exec_ctx = ExecutionContext(
            mean_confidence=self._self_model.mean_confidence,
            error_rate=self._self_model.error_rate,
            retry_count=0,
            max_retries=self._settings.max_retries_per_cycle,
        )
        ctx = PlanningContext(
            intent=intent_result,
            working_memory=working_memory,
            capabilities=[c.name for c in self._self_model.capabilities],
            policy_decision=policy_decision,
            exec_ctx=exec_ctx,
            session_id=self._state.session_id,
            cycle_id=cycle_id,
        )

        # Step 5: Tool selection override.
        #   If ToolSelector finds a matching file tool, create a direct
        #   tool dispatch plan instead of going through the generic planner.
        tool_plan = None
        if self._tool_selector is not None:
            tool_name = self._tool_selector.select(
                intent_result.intent, raw_input.text,
            )
            if tool_name:
                tool_plan = self._create_tool_plan(
                    tool_name, raw_input.text, working_memory,
                )
                self._emit_audit(
                    "tool_selection", "select",
                    {"tool": tool_name},
                    {"matched": True},
                )

        # Step 6: Planning (skipped if tool was selected).
        t0 = time.perf_counter_ns()
        if tool_plan is not None:
            plan = tool_plan
        else:
            plan = self._planner.create_plan(ctx)
        self._state.active_plan = plan
        self._emit_audit(
            "planning",
            "create_plan",
            {"intent": intent_result.intent, "mode": plan.mode.value},
            {"plan_id": plan.plan_id, "steps": len(plan.steps), "confidence": plan.confidence},
            duration_ms=self._elapsed_ms(t0),
        )

        # Step 6: Execution.
        t0 = time.perf_counter_ns()
        exec_config = ExecutionConfig(
            plan_timeout_ms=int(self._settings.planning_timeout_s * 1000),
            max_retries_per_cycle=self._settings.max_retries_per_cycle,
            is_fallback=plan.mode.value == "fallback",
            session_id=self._state.session_id,
            cycle_id=cycle_id,
            downgrade_active=policy_decision.verdict == PolicyVerdict.DOWNGRADE_MODE,
        )
        trace = self._executor.execute(plan, policy_decision=policy_decision, config=exec_config)
        self._emit_audit(
            "execution",
            "execute_plan",
            {"plan_id": plan.plan_id},
            {
                "outcome": trace.outcome.value,
                "completed": trace.actions_completed,
                "failed": trace.actions_failed,
                "skipped": trace.actions_skipped,
                "retries": trace.retries_total,
            },
            duration_ms=self._elapsed_ms(t0),
        )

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

        # Record conversation turns for sliding window.
        self._state.append_turn("user", raw_input.text)
        self._state.append_turn("agent", content)

        return response

    # ── Private ─────────────────────────────────────────────────

    @staticmethod
    def _extract_filepath(text: str) -> str:
        """Extract a filename from user text via simple pattern matching."""
        import re
        # Match patterns like "notes.txt", "docs/readme.md", "file.py"
        match = re.search(r'[\w./\\-]+\.\w+', text)
        return match.group(0) if match else ""

    def _create_tool_plan(
        self,
        tool_name: str,
        user_text: str,
        working_memory: list[MemoryEntry],
    ) -> Plan:
        """Build a direct-dispatch Plan for a matched file tool.

        Returns a Plan whose steps carry ``capability_id`` so the
        executor dispatches through the CapabilityRegistry.
        """
        import hashlib
        seed = hashlib.sha256(
            f"{self._state.session_id}-{self._state.cycle_count}-tool".encode()
        ).hexdigest()[:16]
        plan_id = f"tool-{seed}"

        filepath = self._extract_filepath(user_text)
        cap_id = self._tool_cap_map.get(tool_name, "")
        steps: list[PlannedAction] = []

        if tool_name == "file.read" and filepath:
            steps.append(PlannedAction(
                action_id=f"{plan_id}-read-0",
                action_type=ActionType.TOOL,
                name="file.read",
                parameters={
                    "capability_id": cap_id,
                    "path": filepath,
                    "_plan_id": plan_id,
                },
                description=f"Read file '{filepath}'.",
                risk_level=RiskLevel.LOW,
                source=StepSource.DETERMINISTIC,
            ))

        elif tool_name == "file.write" and filepath:
            # Step 1: LLM generates the content.
            memory_context = "\n".join(
                f"- [{m.source.value}] {m.content}" for m in working_memory
            )
            prompt = (
                f"The user asked: {user_text}\n\n"
                f"Generate ONLY the file content to write. "
                f"No explanations, no markdown fences — just the raw content.\n"
                f"Context:\n{memory_context}"
            )
            generated = ""
            try:
                generated = self._planner._llm.generate(prompt, temperature=0.0)
            except Exception:
                logger.warning("LLM content generation failed for file.write.")
                generated = f"(content generation failed for: {user_text})"

            steps.append(PlannedAction(
                action_id=f"{plan_id}-write-0",
                action_type=ActionType.TOOL,
                name="file.write",
                parameters={
                    "capability_id": self._tool_cap_map.get("file.write", ""),
                    "path": filepath,
                    "content": generated.strip(),
                    "_plan_id": plan_id,
                },
                description=f"Write generated content to '{filepath}'.",
                risk_level=RiskLevel.MEDIUM,
                source=StepSource.DETERMINISTIC,
            ))

        elif tool_name == "file.summarize" and filepath:
            steps.append(PlannedAction(
                action_id=f"{plan_id}-summarize-0",
                action_type=ActionType.TOOL,
                name="file.summarize",
                parameters={
                    "capability_id": self._tool_cap_map.get("file.summarize", ""),
                    "path": filepath,
                    "_plan_id": plan_id,
                },
                description=f"Summarize file '{filepath}'.",
                risk_level=RiskLevel.LOW,
                source=StepSource.DETERMINISTIC,
            ))

        # Fallback: no filepath found or unknown tool.
        if not steps:
            steps.append(PlannedAction(
                action_id=f"{plan_id}-fallback-0",
                action_type=ActionType.OUTPUT,
                name="clarify",
                parameters={
                    "message": f"I matched tool '{tool_name}' but couldn't extract a file path from your request.",
                },
                description="Ask for clarification on missing file path.",
                risk_level=RiskLevel.LOW,
                source=StepSource.DETERMINISTIC,
            ))

        return Plan(
            plan_id=plan_id,
            mode=PlanningMode.SINGLE_STEP,
            steps=steps,
            rationale=f"Direct tool dispatch: {tool_name}",
            confidence=0.9,
        )

    def _assemble_context(self, intent: str) -> list:
        """Query long-term memory + inject conversation window."""
        entries: list[MemoryEntry] = []

        # Long-term memory.
        if self._memory is not None and self._memory.is_available():
            try:
                entries.extend(self._memory.query(tags=[intent], limit=10))
            except Exception:
                logger.warning("Memory query failed; proceeding without context.", exc_info=True)

        # Conversation window — inject last N turns as synthetic MemoryEntries.
        window_size = self._settings.context_window_size
        recent_turns = self._state.conversation_history[-window_size:]
        for i, turn in enumerate(recent_turns):
            entries.append(
                MemoryEntry(
                    id=f"conv-{self._state.session_id}-{i}",
                    content=f"[{turn.role}] {turn.content}",
                    source=MemorySource.INFERRED,
                    relevance_tags=["conversation", intent],
                    trust_level=0.3,
                )
            )

        return entries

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

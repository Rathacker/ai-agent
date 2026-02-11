# src/agent/core/planner.py
"""Planner — converts IntentResult + Context into a serialisable Plan.

Supports four planning modes (SINGLE_STEP, LINEAR, DAG, FALLBACK)
with deterministic mode selection, per-step policy pre-resolution,
LLM validation, and timeout handling.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

from agent.config.settings import AgentSettings
from agent.core.policy import ExecutionContext, PolicyEngine, PolicyEvaluationInput
from agent.models.intent import IntentResult
from agent.models.memory_entry import MemoryEntry
from agent.models.plan import (
    ActionType,
    Plan,
    PlannedAction,
    PlanningMode,
    RiskLevel,
    StepSource,
)
from agent.models.policy import (
    GatePoint,
    PolicyVerdict,
)
from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)

# ── Risk mapping (ActionType × name → RiskLevel) ───────────────

DEFAULT_RISK_MAP: dict[str, RiskLevel] = {
    "llm_generate": RiskLevel.LOW,
    "memory_write": RiskLevel.MEDIUM,
    "memory_delete": RiskLevel.HIGH,
    "plugin_exec": RiskLevel.MEDIUM,
    "file_write": RiskLevel.HIGH,
    "file_delete": RiskLevel.CRITICAL,
    "network_request": RiskLevel.HIGH,
    "clarify": RiskLevel.LOW,
    "report_error": RiskLevel.LOW,
    "ask_owner": RiskLevel.LOW,
}

# ── Complexity keywords ─────────────────────────────────────────

_COMPLEX_KEYWORDS = frozenset({
    "and then", "after that", "followed by", "also",
    "step 1", "step 2", "first", "second", "third",
    "multiple", "several", "batch",
})


class PlanningContext:
    """Assembled context passed to the planner."""

    __slots__ = (
        "intent", "working_memory", "capabilities",
        "owner_prefs", "policy_decision", "exec_ctx",
        "session_id", "cycle_id",
    )

    def __init__(
        self,
        intent: IntentResult,
        working_memory: list[MemoryEntry] | None = None,
        capabilities: list[str] | None = None,
        owner_prefs: dict[str, Any] | None = None,
        policy_decision: Any | None = None,
        exec_ctx: ExecutionContext | None = None,
        session_id: str = "",
        cycle_id: int = 0,
    ) -> None:
        self.intent = intent
        self.working_memory = working_memory or []
        self.capabilities = capabilities or []
        self.owner_prefs = owner_prefs or {}
        self.policy_decision = policy_decision
        self.exec_ctx = exec_ctx or ExecutionContext()
        self.session_id = session_id
        self.cycle_id = cycle_id


class Planner:
    """Generates a Plan from intent + context.

    Mode selection is deterministic. Mode transitions never occur mid-plan.
    FALLBACK mode cannot fail.
    """

    def __init__(
        self,
        llm: LLMPort,
        policy: PolicyEngine | None = None,
        settings: AgentSettings | None = None,
        risk_map: dict[str, RiskLevel] | None = None,
    ) -> None:
        self._llm = llm
        self._policy = policy or PolicyEngine()
        self._settings = settings or AgentSettings()
        self._risk_map = risk_map or DEFAULT_RISK_MAP

    # ── Public API ──────────────────────────────────────────────

    def create_plan(self, ctx: PlanningContext) -> Plan:
        """Produce a Plan for the given context.

        Steps:
        1. Select planning mode (deterministic).
        2. Generate candidate steps.
        3. Pre-resolve policy on each step.
        4. Validate and filter.
        5. Emit immutable Plan.
        """
        t0 = time.perf_counter_ns()

        # Deterministic seed for IDs.
        seed = self._make_seed(ctx.session_id, ctx.cycle_id)
        plan_id = self._deterministic_id(seed, "plan")

        # Check pre-plan policy gate.
        if (
            ctx.policy_decision
            and ctx.policy_decision.verdict == PolicyVerdict.DENIED
        ):
            logger.info("Planning skipped — policy denied intent '%s'.", ctx.intent.intent)
            return self._build_plan(
                plan_id=plan_id,
                mode=PlanningMode.FALLBACK,
                steps=[],
                rationale=f"Denied by policy: {ctx.policy_decision.reason}",
                duration_ns=time.perf_counter_ns() - t0,
            )

        # Check for DOWNGRADE_MODE verdict.
        forced_mode = None
        if (
            ctx.policy_decision
            and ctx.policy_decision.verdict == PolicyVerdict.DOWNGRADE_MODE
        ):
            forced_mode = ctx.policy_decision.required_mode

        # Select mode.
        mode = self._select_mode(ctx, forced_mode)

        # Generate steps based on mode.
        if mode == PlanningMode.FALLBACK:
            steps = self._fallback_steps(ctx, plan_id, seed)
        elif mode == PlanningMode.SINGLE_STEP:
            steps = self._single_step(ctx, plan_id, seed)
        elif mode == PlanningMode.LINEAR:
            steps = self._linear_steps(ctx, plan_id, seed)
        elif mode == PlanningMode.DAG:
            # Phase 2+ : DAG not yet fully implemented; fall back to LINEAR.
            steps = self._linear_steps(ctx, plan_id, seed)
            mode = PlanningMode.LINEAR
        else:
            steps = self._fallback_steps(ctx, plan_id, seed)
            mode = PlanningMode.FALLBACK

        # Per-step policy pre-resolution.
        steps = self._apply_step_policy(steps, ctx, plan_id)

        # Filter out denied steps and cascade dependencies.
        steps = self._cascade_filter(steps)

        # If no steps remain, degrade to FALLBACK.
        if not steps and mode != PlanningMode.FALLBACK:
            logger.warning("All steps filtered by policy; degrading to FALLBACK.")
            steps = self._fallback_steps(ctx, plan_id, seed)
            mode = PlanningMode.FALLBACK

        plan = self._build_plan(
            plan_id=plan_id,
            mode=mode,
            steps=steps,
            rationale=self._build_rationale(ctx, mode, len(steps)),
            duration_ns=time.perf_counter_ns() - t0,
        )

        logger.info(
            "Plan %s [%s] with %d step(s) in %dms.",
            plan.plan_id[:8], plan.mode.value,
            len(plan.steps), plan.planning_duration_ms,
        )
        return plan

    # ── Mode selection ──────────────────────────────────────────

    def _select_mode(
        self,
        ctx: PlanningContext,
        forced_mode: str | None = None,
    ) -> PlanningMode:
        """Deterministic mode selection. No LLM involvement."""
        # Honour forced downgrade.
        if forced_mode:
            try:
                return PlanningMode(forced_mode)
            except ValueError:
                pass

        # Low confidence → FALLBACK.
        if ctx.exec_ctx.mean_confidence < self._settings.confidence_threshold:
            return PlanningMode.FALLBACK

        # LLM unavailable → SINGLE_STEP only.
        if not self._llm.is_available():
            return PlanningMode.SINGLE_STEP

        # Simple intents → SINGLE_STEP.
        simple_intents = {"correction", "simple_query", "greeting", "unknown"}
        if ctx.intent.intent in simple_intents:
            return PlanningMode.SINGLE_STEP

        # Estimate complexity from input text.
        complexity = self._estimate_complexity(ctx)
        if complexity <= 1:
            return PlanningMode.SINGLE_STEP
        if complexity <= self._settings.max_plan_steps:
            return PlanningMode.LINEAR

        return PlanningMode.LINEAR  # DAG deferred to Phase 3.

    @staticmethod
    def _estimate_complexity(ctx: PlanningContext) -> int:
        """Deterministic heuristic — no LLM. Returns 1–10."""
        text = ""
        if ctx.intent and ctx.intent.scores:
            text = " ".join(ctx.intent.scores.keys())

        # Count complexity keywords.
        text_lower = text.lower()
        hits = sum(1 for kw in _COMPLEX_KEYWORDS if kw in text_lower)

        # Memory context depth adds complexity.
        mem_factor = min(len(ctx.working_memory), 3)

        return max(1, min(10, 1 + hits + mem_factor))

    # ── Step generators ─────────────────────────────────────────

    def _single_step(
        self, ctx: PlanningContext, plan_id: str, seed: str
    ) -> list[PlannedAction]:
        """Phase 1: single LLM action per intent."""
        memory_context = "\n".join(
            f"- [{m.source.value}] {m.content}" for m in ctx.working_memory
        )
        return [
            PlannedAction(
                action_id=self._deterministic_id(plan_id, "step_0"),
                action_type=ActionType.LLM,
                name="llm_generate",
                parameters={
                    "intent": ctx.intent.intent,
                    "memory_context": memory_context,
                    "owner_prefs": ctx.owner_prefs,
                },
                description=f"Generate response for intent '{ctx.intent.intent}'.",
                risk_level=self._risk_map.get("llm_generate", RiskLevel.LOW),
                source=StepSource.DETERMINISTIC,
            ),
        ]

    def _linear_steps(
        self, ctx: PlanningContext, plan_id: str, seed: str
    ) -> list[PlannedAction]:
        """Multi-step linear plan via LLM decomposition.

        LLM proposes steps; each is validated against capabilities and schema.
        On LLM failure, degrades to single-step.
        """
        memory_context = "\n".join(
            f"- [{m.source.value}] {m.content}" for m in ctx.working_memory
        )

        prompt = (
            f"Break down the following intent into a sequence of steps.\n"
            f"Intent: {ctx.intent.intent}\n"
            f"Available capabilities: {', '.join(ctx.capabilities)}\n"
            f"Context:\n{memory_context}\n\n"
            f"Respond ONLY with a JSON array of objects, each with:\n"
            f'  {{"name": "capability_name", "type": "llm|tool|plugin|memory|output", '
            f'"description": "why this step", "parameters": {{}}}}\n'
            f"Maximum {self._settings.max_plan_steps} steps."
        )

        retries = self._settings.max_llm_retries_planning + 1
        for attempt in range(retries):
            try:
                raw = self._llm.generate(prompt, temperature=0.0)
                proposed = self._parse_llm_steps(raw)
                if proposed:
                    return self._build_linear_actions(proposed, plan_id, ctx)
            except Exception:
                logger.warning("LLM decomposition attempt %d failed.", attempt + 1)

        # Fallback to single-step on LLM failure.
        logger.warning("LLM decomposition failed; degrading to single-step.")
        return self._single_step(ctx, plan_id, seed)

    def _fallback_steps(
        self, ctx: PlanningContext, plan_id: str, seed: str
    ) -> list[PlannedAction]:
        """FALLBACK: OUTPUT-only clarification. Cannot fail."""
        return [
            PlannedAction(
                action_id=self._deterministic_id(plan_id, "fallback_0"),
                action_type=ActionType.OUTPUT,
                name="clarify",
                parameters={
                    "message": f"I need clarification for intent '{ctx.intent.intent}'.",
                },
                description="Ask owner for clarification (FALLBACK mode).",
                risk_level=RiskLevel.LOW,
                reversible=True,
                source=StepSource.DETERMINISTIC,
            ),
        ]

    # ── LLM output validation ──────────────────────────────────

    def _parse_llm_steps(self, raw: str) -> list[dict[str, Any]]:
        """Parse and validate LLM-proposed steps. Returns empty on failure."""
        try:
            # Extract JSON array from response.
            start = raw.find("[")
            end = raw.rfind("]")
            if start == -1 or end == -1:
                return []
            data = json.loads(raw[start:end + 1])
            if not isinstance(data, list):
                return []
            # Validate each step.
            valid = []
            for item in data:
                if not isinstance(item, dict):
                    continue
                if "name" not in item or "type" not in item:
                    continue
                # Validate action type.
                try:
                    ActionType(item["type"])
                except ValueError:
                    logger.warning("Invalid action type '%s' from LLM.", item.get("type"))
                    continue
                valid.append(item)
            # Cap at max_plan_steps.
            return valid[:self._settings.max_plan_steps]
        except (json.JSONDecodeError, TypeError):
            return []

    def _build_linear_actions(
        self,
        proposed: list[dict[str, Any]],
        plan_id: str,
        ctx: PlanningContext,
    ) -> list[PlannedAction]:
        """Convert validated LLM proposals into PlannedActions with linear deps."""
        actions: list[PlannedAction] = []
        prev_id: str | None = None

        for i, step in enumerate(proposed):
            action_id = self._deterministic_id(plan_id, f"step_{i}")
            action_type = ActionType(step["type"])
            name = str(step["name"])
            risk = self._risk_map.get(name, RiskLevel.MEDIUM)

            action = PlannedAction(
                action_id=action_id,
                action_type=action_type,
                name=name,
                parameters=step.get("parameters", {}),
                depends_on=[prev_id] if prev_id else [],
                description=step.get("description", ""),
                risk_level=risk,
                source=StepSource.LLM_GENERATED,
            )
            actions.append(action)
            prev_id = action_id

        return actions

    # ── Per-step policy pre-resolution ──────────────────────────

    def _apply_step_policy(
        self,
        steps: list[PlannedAction],
        ctx: PlanningContext,
        plan_id: str,
    ) -> list[PlannedAction]:
        """Evaluate each step against policy before plan emission."""
        resolved: list[PlannedAction] = []
        for step in steps:
            decision = self._policy.evaluate(PolicyEvaluationInput(
                gate=GatePoint.STEP_GATE,
                intent=ctx.intent,
                action=step,
                capabilities=ctx.capabilities,
                exec_ctx=ctx.exec_ctx,
                session_id=ctx.session_id,
                cycle_id=ctx.cycle_id,
            ))

            if decision.verdict == PolicyVerdict.DENIED:
                logger.info("Step '%s' denied by policy.", step.name)
                # Mark as denied — will be removed by cascade filter.
                step.description = f"[DENIED] {step.description}"
                step.parameters["_policy_denied"] = True
                resolved.append(step)
                continue

            if decision.verdict == PolicyVerdict.REQUIRE_CONFIRMATION:
                step.requires_confirmation = True

            if decision.verdict == PolicyVerdict.MODIFY and decision.modifications:
                step.parameters.update(decision.modifications)

            resolved.append(step)

        return resolved

    def _cascade_filter(self, steps: list[PlannedAction]) -> list[PlannedAction]:
        """Remove denied steps and all transitive dependents."""
        denied_ids: set[str] = set()

        # Collect directly denied.
        for step in steps:
            if step.parameters.get("_policy_denied"):
                denied_ids.add(step.action_id)

        # Transitive closure.
        changed = True
        while changed:
            changed = False
            for step in steps:
                if step.action_id in denied_ids:
                    continue
                if any(dep in denied_ids for dep in step.depends_on):
                    denied_ids.add(step.action_id)
                    changed = True

        # Filter and clean.
        result = []
        for step in steps:
            if step.action_id not in denied_ids:
                step.parameters.pop("_policy_denied", None)
                result.append(step)

        if denied_ids:
            logger.info("Policy cascade removed %d step(s).", len(denied_ids))

        return result

    # ── Deterministic ID generation ─────────────────────────────

    @staticmethod
    def _make_seed(session_id: str, cycle_id: int) -> str:
        return hashlib.sha256(f"{session_id}:{cycle_id}".encode()).hexdigest()[:16]

    @staticmethod
    def _deterministic_id(parent: str, suffix: str) -> str:
        return hashlib.sha256(f"{parent}:{suffix}".encode()).hexdigest()[:16]

    # ── Plan builder ────────────────────────────────────────────

    @staticmethod
    def _build_plan(
        plan_id: str,
        mode: PlanningMode,
        steps: list[PlannedAction],
        rationale: str,
        duration_ns: int,
    ) -> Plan:
        return Plan(
            plan_id=plan_id,
            mode=mode,
            steps=steps,
            rationale=rationale,
            confidence=1.0 if steps else 0.0,
            planning_duration_ms=max(1, duration_ns // 1_000_000),
        )

    @staticmethod
    def _build_rationale(ctx: PlanningContext, mode: PlanningMode, step_count: int) -> str:
        return (
            f"Mode={mode.value}, intent='{ctx.intent.intent}', "
            f"steps={step_count}, "
            f"confidence={ctx.exec_ctx.mean_confidence:.2f}."
        )

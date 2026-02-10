# src/agent/core/planner.py
"""Planner — converts IntentResult + Context into a serialisable Plan.

Phase 1: single-step plans (one action per intent).
May evolve to multi-step or tree-of-thought behind the same interface.
"""
from __future__ import annotations

import uuid
import logging
from typing import Any

from agent.models.intent import IntentResult
from agent.models.memory_entry import MemoryEntry
from agent.models.plan import ActionType, Plan, PlannedAction
from agent.models.policy import PolicyDecision, PolicyVerdict
from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)


class PlanningContext:
    """Assembled context passed to the planner."""

    def __init__(
        self,
        intent: IntentResult,
        working_memory: list[MemoryEntry],
        capabilities: list[str],
        owner_prefs: dict[str, Any] | None = None,
        policy_decision: PolicyDecision | None = None,
    ) -> None:
        self.intent = intent
        self.working_memory = working_memory
        self.capabilities = capabilities
        self.owner_prefs = owner_prefs or {}
        self.policy_decision = policy_decision


class Planner:
    """Generates a Plan from intent + context.

    Phase 1 is deliberately simple: one LLM action per intent.
    The planner checks the policy decision and refuses to plan
    if the intent was denied.
    """

    def __init__(self, llm: LLMPort) -> None:
        self._llm = llm

    def create_plan(self, ctx: PlanningContext) -> Plan:
        """Produce a Plan for the given context.

        If the policy gate denied the intent, returns an empty plan
        with a rationale explaining why.
        """
        if (
            ctx.policy_decision
            and ctx.policy_decision.verdict == PolicyVerdict.DENIED
        ):
            logger.info("Planning skipped — policy denied intent '%s'.", ctx.intent.intent)
            return Plan(
                plan_id=str(uuid.uuid4()),
                steps=[],
                rationale=f"Denied by policy: {ctx.policy_decision.reason}",
            )

        # Phase 1: single-step plan — ask the LLM to respond.
        memory_context = "\n".join(
            f"- [{m.source.value}] {m.content}" for m in ctx.working_memory
        )

        action = PlannedAction(
            action_id=str(uuid.uuid4()),
            action_type=ActionType.LLM,
            name="llm_generate",
            parameters={
                "intent": ctx.intent.intent,
                "memory_context": memory_context,
                "owner_prefs": ctx.owner_prefs,
            },
            description=f"Generate response for intent '{ctx.intent.intent}'.",
        )

        plan = Plan(
            plan_id=str(uuid.uuid4()),
            steps=[action],
            rationale=f"Single-step plan for intent '{ctx.intent.intent}' (Phase 1).",
        )
        logger.info("Plan created: %s with %d step(s).", plan.plan_id, len(plan.steps))
        return plan

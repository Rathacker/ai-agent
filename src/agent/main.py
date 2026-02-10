# src/agent/main.py
"""CLI entry point — wires all components and runs the agent REPL.

Usage:
    python -m agent.main
"""
from __future__ import annotations

import sys

from agent.adapters.llm.local_adapter import LocalLLMAdapter
from agent.adapters.output.cli_adapter import CLIOutputAdapter
from agent.config.settings import AgentSettings
from agent.core.executor import Executor
from agent.core.intent import IntentClassifier
from agent.core.orchestrator import Orchestrator
from agent.core.planner import Planner
from agent.core.policy import PolicyEngine
from agent.core.reflection import Reflector
from agent.core.state import new_session
from agent.models.state import SelfModel
from agent.ports.input_port import RawInput


BANNER = """
+==============================================================+
|                                                              |
|      *  Personal AI Agent  *                                 |
|      Local-first  |  Modular  |  Deterministic               |
|                                                              |
|      Type anything to begin. Type 'quit' or 'exit' to stop.  |
|                                                              |
+==============================================================+
"""


def build_orchestrator(owner_id: str = "owner") -> Orchestrator:
    """Wire all components with safe defaults."""
    settings = AgentSettings()
    llm = LocalLLMAdapter(prefix="[Agent] ")
    state = new_session(owner_id=owner_id)
    self_model = SelfModel()
    policy = PolicyEngine()

    return Orchestrator(
        state=state,
        self_model=self_model,
        settings=settings,
        intent_classifier=IntentClassifier(),
        planner=Planner(llm=llm),
        executor=Executor(llm=llm, policy=policy),
        reflector=Reflector(settings=settings),
        policy=policy,
        memory=None,       # no persistence yet — add SQLiteMemoryAdapter to enable
        output=CLIOutputAdapter(),
    )


def main() -> None:
    print(BANNER)
    orch = build_orchestrator()
    print(f"  Session : {orch.state.session_id}")
    print(f"  Owner   : {orch.state.owner_id}")
    print(f"  LLM     : LocalLLM (echo/stub - swap for OpenAI adapter)\n")

    while True:
        try:
            text = input("you >>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not text:
            continue
        if text.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        raw = RawInput(text=text, modality="cli")
        response = orch.run_cycle(raw)

        # Show cycle stats.
        cycle = orch.state.cycle_count
        mean_conf = orch.self_model.mean_confidence
        print(f"  [cycle {cycle} | mean confidence: {mean_conf:.0%}]\n")


if __name__ == "__main__":
    main()

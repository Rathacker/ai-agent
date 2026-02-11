# src/agent/main.py
"""CLI entry point — wires all components and runs the agent REPL.

Usage:
    python -m agent.main
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

from agent.adapters.llm.local_adapter import LocalLLMAdapter
from agent.adapters.output.cli_adapter import CLIOutputAdapter
from agent.config.settings import AgentSettings
from agent.core.capability_registry import CapabilityRegistry
from agent.core.executor import CapabilityBindings, Executor
from agent.core.intent import IntentClassifier
from agent.core.orchestrator import Orchestrator
from agent.core.planner import Planner
from agent.core.policy import PolicyEngine
from agent.core.reflection import Reflector
from agent.core.state import new_session
from agent.core.tool_selector import ToolSelector
from agent.models.capability import (
    ActionDescriptor,
    CapabilityDescriptor,
    CapabilityType,
    SideEffect,
    SideEffectTarget,
    MutationType,
)
from agent.models.plan import ExecutionConfig
from agent.models.state import SelfModel
from agent.plugins.tools.file_read import FileReadHandler
from agent.plugins.tools.file_write import FileWriteHandler
from agent.plugins.tools.file_summarize import FileSummarizeHandler
from agent.ports.capability_port import CapabilityHandler
from agent.ports.input_port import RawInput
from agent.ports.llm_port import LLMPort

logger = logging.getLogger(__name__)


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


# ── Built-in capability handlers ──────────────────────────────


class _OutputCapabilityHandler(CapabilityHandler):
    """Built-in handler for OUTPUT actions (clarify, report_error, ask_owner)."""

    def execute(self, action_name: str, params: dict) -> str:
        return params.get("message", str(params))

    def health_check(self) -> bool:
        return True


_OUTPUT_DESCRIPTOR = CapabilityDescriptor(
    capability_id="cap.messaging.output.v1",
    capability_type=CapabilityType.MESSAGING,
    display_name="Output",
    description="Built-in text output capability for agent responses.",
    actions=[
        ActionDescriptor(action_name="clarify", description="Ask the user for clarification.", read_only=True),
        ActionDescriptor(action_name="report_error", description="Report an error to the user.", read_only=True),
        ActionDescriptor(action_name="ask_owner", description="Ask the owner for approval.", read_only=True),
    ],
    owner_approved=True,
)


# ── File tool descriptors ─────────────────────────────────────


_FILE_READ_DESCRIPTOR = CapabilityDescriptor(
    capability_id="cap.io.file_read.v1",
    capability_type=CapabilityType.IO,
    display_name="File Read",
    description="Read files from the sandboxed workspace.",
    actions=[
        ActionDescriptor(
            action_name="file.read",
            description="Read a file from the workspace.",
            input_schema={"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            read_only=True,
            risk_level="low",
            side_effects=[
                SideEffect(target=SideEffectTarget.FILESYSTEM, scope="workspace/**", mutation_type=MutationType.READ),
            ],
        ),
    ],
    owner_approved=True,
)

_FILE_WRITE_DESCRIPTOR = CapabilityDescriptor(
    capability_id="cap.io.file_write.v1",
    capability_type=CapabilityType.IO,
    display_name="File Write",
    description="Write files to the sandboxed workspace.",
    actions=[
        ActionDescriptor(
            action_name="file.write",
            description="Write content to a file in the workspace.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            read_only=False,
            risk_level="high",
            requires_confirmation=True,
            side_effects=[
                SideEffect(target=SideEffectTarget.FILESYSTEM, scope="workspace/**", mutation_type=MutationType.WRITE),
            ],
        ),
    ],
    owner_approved=True,
)

_FILE_SUMMARIZE_DESCRIPTOR = CapabilityDescriptor(
    capability_id="cap.io.file_summarize.v1",
    capability_type=CapabilityType.IO,
    display_name="File Summarize",
    description="Read a file and return an LLM-generated summary.",
    actions=[
        ActionDescriptor(
            action_name="file.summarize",
            description="Summarize the contents of a workspace file.",
            input_schema={
                "type": "object",
                "properties": {"path": {"type": "string"}, "max_tokens": {"type": "integer"}},
                "required": ["path"],
            },
            read_only=True,
            risk_level="low",
            side_effects=[
                SideEffect(target=SideEffectTarget.FILESYSTEM, scope="workspace/**", mutation_type=MutationType.READ),
            ],
        ),
    ],
    owner_approved=True,
)


# ── LLM provider factory ─────────────────────────────────────


def _create_llm(settings: AgentSettings) -> LLMPort:
    """Create the appropriate LLM adapter based on settings."""
    provider = settings.llm_provider.lower()

    if provider == "ollama":
        from agent.adapters.llm.ollama_adapter import OllamaAdapter
        adapter = OllamaAdapter(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
        )
        if adapter.is_available():
            logger.info("Using Ollama LLM (%s @ %s)", settings.ollama_model, settings.ollama_base_url)
            return adapter
        logger.warning("Ollama not available; falling back to local stub.")
        return LocalLLMAdapter(prefix="[Agent] ")

    if provider == "openai":
        try:
            from agent.adapters.llm.openai_adapter import OpenAIAdapter
            return OpenAIAdapter()
        except Exception:
            logger.warning("OpenAI adapter unavailable; falling back to local stub.")
            return LocalLLMAdapter(prefix="[Agent] ")

    # Default: local stub.
    return LocalLLMAdapter(prefix="[Agent] ")


def build_orchestrator(owner_id: str = "owner") -> Orchestrator:
    """Wire all components with safe defaults."""
    settings = AgentSettings()
    llm = _create_llm(settings)
    output = CLIOutputAdapter()
    state = new_session(owner_id=owner_id)
    self_model = SelfModel()
    policy = PolicyEngine()

    # Workspace root for file tools.
    workspace = Path(settings.allowed_root_dir)
    workspace.mkdir(parents=True, exist_ok=True)

    # Capability registry with built-in capabilities.
    registry = CapabilityRegistry()

    # OUTPUT capability.
    registry.register(_OUTPUT_DESCRIPTOR, _OutputCapabilityHandler())
    registry.validate("cap.messaging.output.v1")
    registry.activate("cap.messaging.output.v1")

    # FILE.READ capability.
    registry.register(_FILE_READ_DESCRIPTOR, FileReadHandler(workspace))
    registry.validate("cap.io.file_read.v1")
    registry.activate("cap.io.file_read.v1")

    # FILE.WRITE capability.
    registry.register(_FILE_WRITE_DESCRIPTOR, FileWriteHandler(workspace))
    registry.validate("cap.io.file_write.v1")
    registry.activate("cap.io.file_write.v1")

    # FILE.SUMMARIZE capability.
    registry.register(_FILE_SUMMARIZE_DESCRIPTOR, FileSummarizeHandler(workspace, llm))
    registry.validate("cap.io.file_summarize.v1")
    registry.activate("cap.io.file_summarize.v1")

    # Tool selector.
    tool_selector = ToolSelector(
        registered_tools=frozenset({"file.read", "file.write", "file.summarize"}),
    )

    bindings = CapabilityBindings(llm=llm, output=output)
    exec_config = ExecutionConfig(
        plan_timeout_ms=settings.executor_plan_timeout_ms,
        default_action_timeout_ms=settings.executor_default_action_timeout_ms,
        max_failed_steps_before_downgrade=settings.executor_max_failed_steps_before_downgrade,
    )

    # Determine LLM provider label for banner.
    provider_label = settings.llm_provider
    if settings.llm_provider == "ollama":
        provider_label = f"Ollama ({settings.ollama_model})"
    elif settings.llm_provider == "local":
        provider_label = "LocalLLM (echo/stub)"

    # Map tool action names → capability IDs for registry dispatch.
    tool_capability_map = {
        "file.read": "cap.io.file_read.v1",
        "file.write": "cap.io.file_write.v1",
        "file.summarize": "cap.io.file_summarize.v1",
    }

    return Orchestrator(
        state=state,
        self_model=self_model,
        settings=settings,
        intent_classifier=IntentClassifier(),
        planner=Planner(llm=llm, policy=policy, settings=settings),
        executor=Executor(config=exec_config, bindings=bindings, registry=registry, policy=policy),
        reflector=Reflector(settings=settings),
        policy=policy,
        memory=None,       # no persistence yet — add SQLiteMemoryAdapter to enable
        output=output,
        tool_selector=tool_selector,
        tool_capability_map=tool_capability_map,
    ), provider_label


def main() -> None:
    print(BANNER)
    orch, provider_label = build_orchestrator()
    print(f"  Session : {orch.state.session_id}")
    print(f"  Owner   : {orch.state.owner_id}")
    print(f"  LLM     : {provider_label}")
    print(f"  Tools   : file.read, file.write, file.summarize\n")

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
        history_len = len(orch.state.conversation_history)
        print(f"  [cycle {cycle} | confidence: {mean_conf:.0%} | history: {history_len} turns]\n")


if __name__ == "__main__":
    main()

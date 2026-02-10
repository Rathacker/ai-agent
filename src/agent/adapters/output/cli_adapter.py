# src/agent/adapters/output/cli_adapter.py
"""CLI output adapter — writes to stdout."""
from __future__ import annotations

from agent.ports.output_port import AgentResponse, OutputPort


class CLIOutputAdapter(OutputPort):
    """Delivers agent responses to the command line."""

    def deliver(self, response: AgentResponse) -> None:
        confidence_pct = round(response.confidence * 100)
        print(f"\n[Agent] (confidence: {confidence_pct}%)\n{response.content}\n")

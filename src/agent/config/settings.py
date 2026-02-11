# src/agent/config/settings.py
"""Centralised configuration — Pydantic Settings, loaded from env / YAML.

All configurable values with their conservative defaults.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings
from pydantic import Field


class AgentSettings(BaseSettings):
    """Root configuration for the personal AI agent.

    Values are loaded from environment variables (prefixed ``AGENT_``)
    or a YAML/env file.  All fields have safe defaults.
    """

    model_config = {"env_prefix": "AGENT_"}

    # ── Reflection ──────────────────────────────────────────────
    max_reflection_depth: int = Field(
        default=1,
        ge=1,
        description="Maximum reflection passes per pipeline cycle.",
    )

    # ── Confidence ──────────────────────────────────────────────
    confidence_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description="Below this, agent asks owner instead of acting.",
    )
    confidence_window_size: int = Field(
        default=20,
        ge=1,
        description="Rolling window size for confidence history.",
    )

    # ── Memory scoring weights (must sum to 1.0 when all active) ─
    scoring_w1_tag_overlap: float = Field(default=0.35, ge=0.0, le=1.0)
    scoring_w2_recency: float = Field(default=0.25, ge=0.0, le=1.0)
    scoring_w3_trust: float = Field(default=0.20, ge=0.0, le=1.0)
    scoring_w4_frequency: float = Field(default=0.05, ge=0.0, le=1.0)
    scoring_w5_embedding: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Auto-zeroed if no vector store; redistributed to w1–w4.",
    )

    # ── Audit ───────────────────────────────────────────────────
    audit_max_payload_bytes: int = Field(
        default=4096,
        ge=256,
        description="Max serialised size for inputs/outputs in AuditEvent.",
    )
    audit_rotation_mb: int = Field(
        default=50,
        ge=1,
        description="Rotate audit log file at this size (MB).",
    )
    audit_log_path: str = Field(
        default="data/audit.jsonl",
        description="Path to the audit log file (relative to project root).",
    )

    # ── Cloud sync ──────────────────────────────────────────────
    cloud_sync_enabled: bool = Field(default=False)

    # ── Plugin sandbox ──────────────────────────────────────────
    plugin_max_runtime_s: int = Field(default=30, ge=1)
    plugin_max_memory_mb: int = Field(default=128, ge=16)

    # ── Retry budget ────────────────────────────────────────────
    max_retries_per_cycle: int = Field(
        default=2,
        ge=0,
        description="Maximum retry attempts on execution errors within one cycle.",
    )

    # ── Planning ────────────────────────────────────────────────
    planning_timeout_s: float = Field(
        default=10.0,
        ge=1.0,
        description="Wall-clock budget for plan generation.",
    )
    max_plan_steps: int = Field(
        default=10,
        ge=1,
        description="Maximum actions in a single plan.",
    )
    max_llm_retries_planning: int = Field(
        default=1,
        ge=0,
        description="LLM call retries within a single planning invocation.",
    )

    # ── Policy ──────────────────────────────────────────────────
    policy_max_denials_per_cycle: int = Field(
        default=3,
        ge=1,
        description="DENY count in one cycle before forcing FALLBACK.",
    )
    policy_max_session_denials: int = Field(
        default=5,
        ge=1,
        description="Consecutive cross-cycle denials before session-level deny.",
    )
    confirmation_default_ttl_s: int = Field(
        default=300,
        ge=1,
        description="Default time-to-live for confirmation tokens.",
    )

    # ── Executor ────────────────────────────────────────────────
    executor_plan_timeout_ms: int = Field(
        default=30_000,
        ge=0,
        description="Wall-clock budget for entire plan execution (ms). 0 = unlimited.",
    )
    executor_default_action_timeout_ms: int = Field(
        default=10_000,
        ge=0,
        description="Default per-action timeout (ms). 0 = unlimited.",
    )
    executor_max_failed_steps_before_downgrade: int = Field(
        default=3,
        ge=1,
        description="Consecutive failed steps before triggering downgrade.",
    )

    # ── Capabilities ────────────────────────────────────────────
    capability_drain_timeout_ms: int = Field(
        default=5_000,
        ge=0,
        description="Time to wait for in-flight invocations during capability deactivation.",
    )

    # ── File tool sandbox ───────────────────────────────────────
    allowed_root_dir: str = Field(
        default="workspace",
        description="Root directory for sandboxed file operations (relative to project root).",
    )

    # ── LLM provider ───────────────────────────────────────────
    llm_provider: str = Field(
        default="local",
        description="LLM backend: 'local' (stub), 'ollama', or 'openai'.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL for the Ollama API server.",
    )
    ollama_model: str = Field(
        default="llama3.1",
        description="Ollama model name (must be pulled locally).",
    )

    # ── Conversation memory ────────────────────────────────────
    context_window_size: int = Field(
        default=6,
        ge=1,
        le=50,
        description="Number of recent conversation turns injected as context.",
    )


def get_settings() -> AgentSettings:
    """Factory for the singleton settings instance."""
    return AgentSettings()

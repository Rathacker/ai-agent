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


def get_settings() -> AgentSettings:
    """Factory for the singleton settings instance."""
    return AgentSettings()

# src/agent/models/capability.py
"""Capability interface data models.

Defines the universal capability contract: descriptors, action catalogs,
side-effect declarations, permission scopes, resource bounds, and audit
entries.  All capabilities — regardless of modality — use these schemas.

Design reference: Stage-9 Capability Interfaces specification.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enumerations ───────────────────────────────────────────────


class CapabilityType(str, Enum):
    """Top-level capability category."""

    IO = "io"                   # File, clipboard, stdin/stdout
    SYSTEM = "system"           # OS inspection, process control
    UI = "ui"                   # Windows, dialogs, screenshots
    SENSOR = "sensor"           # GPS, accelerometer, camera, mic
    NETWORK = "network"         # HTTP, WebSocket, API calls
    VOICE = "voice"             # STT, TTS
    VISION = "vision"           # Image capture / analysis
    AUTOMATION = "automation"   # Scheduled tasks, RPA, CI/CD
    MESSAGING = "messaging"     # Chat, notifications, email, SMS
    CUSTOM = "custom"           # IoT, robotics, future modalities


class SandboxLevel(str, Enum):
    """Isolation tier for capability execution."""

    NONE = "none"               # In-process, same memory space
    PROCESS = "process"         # Separate process, IPC via pipes
    CONTAINER = "container"     # OS-level containerization
    VM = "vm"                   # Full virtual machine


class SideEffectTarget(str, Enum):
    """What external resource a side effect touches."""

    FILESYSTEM = "filesystem"
    NETWORK = "network"
    UI = "ui"
    HARDWARE = "hardware"
    USER_DATA = "user_data"
    PROCESS = "process"
    CLIPBOARD = "clipboard"
    NOTIFICATION = "notification"


class MutationType(str, Enum):
    """How the side effect mutates the target."""

    READ = "read"
    WRITE = "write"
    DELETE = "delete"
    SEND = "send"
    RECEIVE = "receive"
    LAUNCH = "launch"
    STOP = "stop"


class ProcessScope(str, Enum):
    """Scope of process-level access."""

    NONE = "none"
    SELF = "self"               # Agent's own process
    USER = "user"               # Current user's processes
    SYSTEM = "system"           # System-wide


class CapabilityState(str, Enum):
    """Lifecycle state of a registered capability."""

    UNREGISTERED = "unregistered"
    REGISTERED = "registered"
    VALIDATED = "validated"
    ACTIVE = "active"
    INACTIVE = "inactive"
    REVOKED = "revoked"


# ── Schemas ────────────────────────────────────────────────────


class RateLimit(BaseModel):
    """Invocation rate constraint."""

    max_invocations: int = Field(..., ge=1, description="Max calls per window.")
    window_seconds: int = Field(..., ge=1, description="Window duration.")
    burst_allowed: int = Field(default=0, ge=0, description="Burst above steady-state.")


class ResourceBounds(BaseModel):
    """Resource budget per invocation."""

    max_cpu_ms: int = Field(default=5_000, ge=0)
    max_memory_mb: int = Field(default=256, ge=0)
    max_io_bytes: int = Field(default=10_485_760, ge=0)         # 10 MB
    max_network_bytes: int = Field(default=10_485_760, ge=0)    # 10 MB
    max_concurrent: int = Field(default=1, ge=1)
    rate_limit: RateLimit | None = Field(default=None)


class SideEffect(BaseModel):
    """Declared side effect of a capability action."""

    target: SideEffectTarget
    scope: str = Field(..., description="Human-readable scope (e.g., '~/Documents/**').")
    mutation_type: MutationType
    reversible: bool = False
    description: str = ""


class PermissionScope(BaseModel):
    """What external resources a capability is allowed to touch."""

    filesystem_paths: list[str] = Field(default_factory=list)
    network_domains: list[str] = Field(default_factory=list)
    environment_vars: list[str] = Field(default_factory=list)
    os_permissions: list[str] = Field(default_factory=list)
    credential_ids: list[str] = Field(default_factory=list)
    process_scope: ProcessScope = ProcessScope.NONE
    data_classifications: list[str] = Field(default_factory=list)


class FailureModeDescriptor(BaseModel):
    """A declared failure type for a capability."""

    failure_name: str
    failure_class: str = Field(
        ..., description="Maps to FailureClass in plan models (e.g., 'transient')."
    )
    retryable: bool = False
    description: str = ""
    expected_frequency: str = Field(
        default="rare", description="'rare' | 'occasional' | 'expected'."
    )


class ActionDescriptor(BaseModel):
    """A single action exposed by a capability."""

    action_name: str = Field(..., description="Unique within the capability.")
    description: str = ""
    input_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema for input validation.",
    )
    output_schema: dict[str, Any] = Field(
        default_factory=dict,
        description="JSON Schema for output validation.",
    )
    side_effects: list[SideEffect] = Field(default_factory=list)
    idempotent: bool = False
    read_only: bool = False
    requires_confirmation: bool = False
    max_execution_ms: int = Field(default=10_000, ge=0)
    rate_limit: RateLimit | None = None
    risk_level: str = Field(
        default="low", description="'low' | 'medium' | 'high' | 'critical'."
    )


class CapabilityDescriptor(BaseModel):
    """Universal capability contract.

    Immutable per version.  Every field is explicit — no implicit
    privilege, no hidden side effects, no dynamic action creation.
    """

    capability_id: str = Field(
        ..., description="Stable, globally unique (e.g., 'cap.messaging.output.v1')."
    )
    version: str = Field(default="1.0.0", description="SemVer.  Immutable per version.")
    capability_type: CapabilityType
    display_name: str = ""
    description: str = ""
    actions: list[ActionDescriptor] = Field(
        default_factory=list, description="Exhaustive action catalog."
    )
    permissions: PermissionScope = Field(default_factory=PermissionScope)
    resource_bounds: ResourceBounds = Field(default_factory=ResourceBounds)
    failure_modes: list[FailureModeDescriptor] = Field(default_factory=list)
    sandbox_level: SandboxLevel = SandboxLevel.NONE
    enabled: bool = True
    owner_approved: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def get_action(self, action_name: str) -> ActionDescriptor | None:
        """Look up an action by name.  O(n) but catalogs are small."""
        for a in self.actions:
            if a.action_name == action_name:
                return a
        return None


class ValidationResult(BaseModel):
    """Result of validating a capability descriptor."""

    valid: bool = True
    errors: list[str] = Field(default_factory=list)


class CapabilityAuditEntry(BaseModel):
    """Audit record emitted per capability invocation."""

    invocation_id: str
    capability_id: str
    action_name: str
    plan_id: str = ""
    action_id: str = ""
    policy_trace_id: str = ""
    inputs_hash: str = ""
    output_hash: str = ""
    side_effects_declared: list[SideEffect] = Field(default_factory=list)
    side_effects_observed: list[str] = Field(default_factory=list)
    execution_ms: int = 0
    failure: FailureModeDescriptor | None = None
    sandbox_violations: list[str] = Field(default_factory=list)
    timestamp_ns: int = 0

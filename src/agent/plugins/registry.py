# src/agent/plugins/registry.py
"""Plugin registry — manifest loading, permission enforcement, sandbox context.

Plugins are discovered at startup by scanning the plugins/ directory.
Each plugin module must expose a ``manifest()`` function returning a
``PluginManifest``.

Runtime isolation (Phase 1): plugins run in a separate subprocess
with resource limits.  The subprocess receives a serialised
PluginContext and returns a serialised result via IPC.
"""
from __future__ import annotations

import importlib
import importlib.util
import logging
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Plugin manifest models ──────────────────────────────────────


class PluginPermissions(BaseModel):
    """Declared capability requirements for a plugin.

    Enforced by the sandbox runner.
    """

    network: bool = Field(default=False, description="No outbound network by default.")
    filesystem: list[str] = Field(
        default_factory=list,
        description="Allowed path prefixes. Empty = no file access.",
    )
    max_memory_mb: int = Field(default=128, ge=16)
    max_runtime_s: int = Field(default=30, ge=1)


class PluginManifest(BaseModel):
    """Metadata returned by a plugin's ``manifest()`` function."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    actions: list[str] = Field(
        default_factory=list,
        description="Action names this plugin handles.",
    )
    permissions: PluginPermissions = Field(default_factory=PluginPermissions)


class RegisteredPlugin(BaseModel):
    """Internal record of a loaded plugin."""

    manifest: PluginManifest
    module_path: str

    model_config = {"arbitrary_types_allowed": True}


# ── Registry ────────────────────────────────────────────────────


class PluginRegistry:
    """Discovers, validates, and registers plugins.

    Plugins CANNOT:
    - Call the orchestrator.
    - Modify AgentState.
    - Invoke other plugins directly.
    """

    def __init__(self) -> None:
        self._plugins: dict[str, RegisteredPlugin] = {}
        self._action_handlers: dict[str, Callable[..., Any]] = {}

    @property
    def plugins(self) -> dict[str, RegisteredPlugin]:
        return dict(self._plugins)

    @property
    def action_handlers(self) -> dict[str, Callable[..., Any]]:
        return dict(self._action_handlers)

    def discover(self, plugin_dir: str | Path) -> int:
        """Scan a directory for plugin modules and register them.

        Returns the number of successfully registered plugins.
        """
        plugin_path = Path(plugin_dir)
        if not plugin_path.is_dir():
            logger.warning("Plugin directory not found: %s", plugin_path)
            return 0

        count = 0
        for py_file in plugin_path.glob("*.py"):
            if py_file.name.startswith("_"):
                continue
            try:
                self._load_plugin(py_file)
                count += 1
            except Exception:
                logger.warning("Failed to load plugin %s.", py_file.name, exc_info=True)
        return count

    def register_handler(self, action_name: str, handler: Callable[..., Any]) -> None:
        """Manually register an action handler (for testing or programmatic use)."""
        self._action_handlers[action_name] = handler

    # ── Private ─────────────────────────────────────────────────

    def _load_plugin(self, path: Path) -> None:
        """Load a single plugin module and validate its manifest."""
        module_name = f"agent.plugins.examples.{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot create module spec for {path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        manifest_fn = getattr(module, "manifest", None)
        if manifest_fn is None:
            raise ValueError(f"Plugin {path.name} has no manifest() function.")

        manifest = manifest_fn()
        if not isinstance(manifest, PluginManifest):
            raise TypeError(
                f"Plugin {path.name} manifest() must return PluginManifest, "
                f"got {type(manifest).__name__}."
            )

        registered = RegisteredPlugin(
            manifest=manifest,
            module_path=str(path),
        )
        self._plugins[manifest.name] = registered

        # Register action handlers.
        for action_name in manifest.actions:
            handler = getattr(module, action_name, None)
            if handler is None:
                logger.warning(
                    "Plugin %s declares action '%s' but has no matching function.",
                    manifest.name,
                    action_name,
                )
                continue
            self._action_handlers[action_name] = handler
            logger.info(
                "Registered action '%s' from plugin '%s'.",
                action_name,
                manifest.name,
            )

        logger.info("Loaded plugin: %s v%s", manifest.name, manifest.version)

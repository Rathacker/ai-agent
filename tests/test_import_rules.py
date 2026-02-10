# tests/test_import_rules.py
"""AST-based import-rule enforcer — fails CI if layer boundaries are violated.

Walks all .py files under src/agent/, parses imports, and asserts
each import conforms to the allowed dependency graph defined in
the architecture document (§5.3).

Run:  pytest tests/test_import_rules.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

# ── Layer definitions ───────────────────────────────────────────

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "agent"

# Map each module prefix to its layer name.
LAYER_MAP: dict[str, str] = {
    "agent.models": "models",
    "agent.config": "config",
    "agent.ports": "ports",
    "agent.core": "core",
    "agent.memory": "memory",
    "agent.adapters": "adapters",
    "agent.plugins": "plugins",
}

# Allowed import targets for each layer.
ALLOWED_IMPORTS: dict[str, set[str]] = {
    "models": set(),                             # stdlib + pydantic only
    "config": set(),                             # stdlib + pydantic-settings only
    "ports": {"models"},
    "core": {"ports", "models", "config"},
    "memory": {"ports", "models", "config"},
    "adapters": {"ports", "models", "config"},   # + provider SDKs (non-agent)
    "plugins": {"ports", "models"},
}


def _classify_import(module_name: str) -> str | None:
    """Classify a dotted import name to a layer, or None if external."""
    for prefix, layer in sorted(LAYER_MAP.items(), key=lambda x: -len(x[0])):
        if module_name.startswith(prefix):
            return layer
    return None


def _extract_imports(filepath: Path) -> list[str]:
    """Parse a Python file and extract all agent-internal import targets."""
    source = filepath.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(filepath))
    except SyntaxError:
        return []

    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    return imports


def _get_layer_for_file(filepath: Path) -> str | None:
    """Determine this file's layer from its path relative to src/agent/."""
    rel = filepath.relative_to(SRC_ROOT)
    parts = rel.parts
    if not parts:
        return None
    top_dir = parts[0]
    for prefix, layer in LAYER_MAP.items():
        if prefix.endswith(top_dir):
            return layer
    return None


def _collect_violations() -> list[str]:
    """Walk all .py files and collect import violations."""
    violations: list[str] = []

    for py_file in sorted(SRC_ROOT.rglob("*.py")):
        source_layer = _get_layer_for_file(py_file)
        if source_layer is None:
            continue

        allowed = ALLOWED_IMPORTS.get(source_layer, set())

        for imp in _extract_imports(py_file):
            target_layer = _classify_import(imp)
            if target_layer is None:
                continue  # external dependency, not our concern
            if target_layer == source_layer:
                continue  # intra-layer imports are always OK

            if target_layer not in allowed:
                rel_path = py_file.relative_to(SRC_ROOT)
                violations.append(
                    f"{rel_path} ({source_layer}) imports {imp} ({target_layer}) "
                    f"— forbidden by layer rules"
                )

    return violations


def test_no_layer_violations() -> None:
    """Assert that no file violates the import layer boundaries."""
    violations = _collect_violations()
    if violations:
        msg = "Import layer violations found:\n" + "\n".join(f"  • {v}" for v in violations)
        pytest.fail(msg)

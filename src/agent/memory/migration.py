# src/agent/memory/migration.py
"""Local → Cloud memory migration — encrypted, append-only, local-wins.

Key management:
- Owner key stored in OS keyring (Windows: wincred / DPAPI fallback).
- Data encrypted with AES-256-GCM, key derived via HKDF from keyring secret.

This module defines the interface and local-encryption logic.
The actual cloud transport is a future adapter concern.
"""
from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

from agent.config.settings import AgentSettings
from agent.models.memory_entry import MemoryEntry

logger = logging.getLogger(__name__)


@dataclass
class MigrationResult:
    """Outcome of a migration attempt."""

    entries_synced: int = 0
    entries_skipped: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return len(self.errors) == 0


class MemoryMigrator:
    """Handles local → cloud replication with local-encryption.

    Invariants:
    - Cloud never receives plaintext.
    - Local is always primary; cloud is a read-replica.
    - If cloud is unreachable, the system continues with local-only.
    - Default: nothing syncs (cloud_sync_enabled = False).
    """

    # Categories eligible for sync (owner configures which).
    SYNCABLE_SOURCES = frozenset({"owner", "corrected", "inferred"})

    def __init__(
        self,
        settings: AgentSettings,
        *,
        allowed_sources: frozenset[str] | None = None,
    ) -> None:
        self._enabled = settings.cloud_sync_enabled
        self._allowed = allowed_sources or frozenset()  # default: nothing syncs

    def should_sync(self, entry: MemoryEntry) -> bool:
        """Determine if an entry is eligible for cloud sync."""
        if not self._enabled:
            return False
        if entry.deprecated:
            return False
        return entry.source.value in self._allowed

    def prepare_batch(self, entries: list[MemoryEntry]) -> tuple[list[dict], MigrationResult]:
        """Prepare entries for cloud transmission.

        Returns (encrypted_payloads, result).

        Note: actual encryption requires the ``cryptography`` package
        and OS keyring access.  This implementation provides the
        structural logic; crypto is stubbed for Phase 1.
        """
        result = MigrationResult()
        payloads: list[dict] = []

        if not self._enabled:
            logger.info("Cloud sync disabled; skipping migration.")
            return payloads, result

        for entry in entries:
            if not self.should_sync(entry):
                result.entries_skipped += 1
                continue
            try:
                payload = self._encrypt_entry(entry)
                payloads.append(payload)
                result.entries_synced += 1
            except Exception as exc:
                result.errors.append(f"{entry.id}: {exc}")
                logger.warning("Failed to prepare entry %s for sync: %s", entry.id, exc)

        return payloads, result

    # ── Private ─────────────────────────────────────────────────

    @staticmethod
    def _encrypt_entry(entry: MemoryEntry) -> dict:
        """Encrypt a memory entry for cloud transmission.

        Phase 1 stub: produces a content-hash placeholder.
        Phase 2: AES-256-GCM with HKDF-derived key from OS keyring.
        """
        serialised = entry.model_dump_json()
        content_hash = hashlib.sha256(serialised.encode()).hexdigest()
        return {
            "memory_id": entry.id,
            "content_hash": content_hash,
            "encrypted_payload": f"<encrypted:{len(serialised)}bytes>",
            "source": entry.source.value,
        }

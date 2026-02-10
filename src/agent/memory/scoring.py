# src/agent/memory/scoring.py
"""Memory relevance scoring — deterministic, explainable, vector-optional.

Default weights:  w1=0.35 (tag), w2=0.25 (recency), w3=0.20 (trust),
                  w4=0.05 (frequency), w5=0.15 (embedding).
If no vector store is present, w5=0 and its weight is redistributed
proportionally across w1–w4.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from dataclasses import dataclass

from agent.config.settings import AgentSettings
from agent.models.memory_entry import MemoryEntry


@dataclass(frozen=True)
class ScoredMemory:
    """A memory entry with its component-level score breakdown."""

    entry: MemoryEntry
    total_score: float
    tag_score: float
    recency_score: float
    trust_score: float
    frequency_score: float
    embedding_score: float


class MemoryScorer:
    """Computes relevance scores for memory entries.

    Every score is individually inspectable (no black-box ranking).
    """

    def __init__(self, settings: AgentSettings, *, vector_store_available: bool = False) -> None:
        w1 = settings.scoring_w1_tag_overlap
        w2 = settings.scoring_w2_recency
        w3 = settings.scoring_w3_trust
        w4 = settings.scoring_w4_frequency
        w5 = settings.scoring_w5_embedding if vector_store_available else 0.0

        # Redistribute w5 proportionally if vector store is absent.
        base_total = w1 + w2 + w3 + w4
        if base_total > 0 and not vector_store_available:
            scale = (base_total + settings.scoring_w5_embedding) / base_total
            w1 *= scale
            w2 *= scale
            w3 *= scale
            w4 *= scale

        total = w1 + w2 + w3 + w4 + w5 or 1.0
        self._w1 = w1 / total
        self._w2 = w2 / total
        self._w3 = w3 / total
        self._w4 = w4 / total
        self._w5 = w5 / total

    def score(
        self,
        entry: MemoryEntry,
        query_tags: list[str],
        query_embedding: list[float] | None = None,
    ) -> ScoredMemory:
        """Score a single memory entry against a query."""
        tag_s = self._tag_overlap(entry.relevance_tags, query_tags)
        recency_s = self._recency_decay(entry.last_accessed)
        trust_s = entry.trust_level
        freq_s = self._frequency_bonus(entry.access_count)
        embed_s = (
            self._embedding_similarity(entry.embedding, query_embedding)
            if entry.embedding and query_embedding
            else 0.0
        )

        total = (
            self._w1 * tag_s
            + self._w2 * recency_s
            + self._w3 * trust_s
            + self._w4 * freq_s
            + self._w5 * embed_s
        )

        return ScoredMemory(
            entry=entry,
            total_score=round(total, 6),
            tag_score=round(tag_s, 6),
            recency_score=round(recency_s, 6),
            trust_score=round(trust_s, 6),
            frequency_score=round(freq_s, 6),
            embedding_score=round(embed_s, 6),
        )

    def score_batch(
        self,
        entries: list[MemoryEntry],
        query_tags: list[str],
        query_embedding: list[float] | None = None,
        *,
        limit: int = 10,
    ) -> list[ScoredMemory]:
        """Score and rank a batch of entries; return top-k."""
        scored = [self.score(e, query_tags, query_embedding) for e in entries]
        scored.sort(key=lambda s: s.total_score, reverse=True)
        return scored[:limit]

    # ── Component functions ─────────────────────────────────────

    @staticmethod
    def _tag_overlap(entry_tags: list[str], query_tags: list[str]) -> float:
        """Fraction of query tags present in entry tags."""
        if not query_tags:
            return 0.0
        entry_set = set(t.lower() for t in entry_tags)
        query_set = set(t.lower() for t in query_tags)
        overlap = entry_set & query_set
        return len(overlap) / len(query_set)

    @staticmethod
    def _recency_decay(last_accessed: datetime) -> float:
        """Exponential decay based on hours since last access.

        Half-life: 72 hours.
        """
        now = datetime.now(timezone.utc)
        hours = max(0.0, (now - last_accessed).total_seconds() / 3600)
        half_life = 72.0
        return math.exp(-0.693 * hours / half_life)

    @staticmethod
    def _frequency_bonus(access_count: int) -> float:
        """Logarithmic bonus for access frequency, capped at 1.0."""
        if access_count <= 0:
            return 0.0
        return min(1.0, math.log1p(access_count) / math.log1p(100))

    @staticmethod
    def _embedding_similarity(a: list[float] | None, b: list[float] | None) -> float:
        """Cosine similarity between two embedding vectors."""
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        mag_a = math.sqrt(sum(x * x for x in a))
        mag_b = math.sqrt(sum(x * x for x in b))
        if mag_a == 0 or mag_b == 0:
            return 0.0
        return max(0.0, dot / (mag_a * mag_b))

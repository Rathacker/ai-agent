# src/agent/core/intent.py
"""IntentClassifier — deterministic, debuggable, replaceable.

Rule-based keyword classifier (Phase 1).
Returns IntentResult with per-intent scores and confidence.
May be upgraded to ML-based behind the same interface.
"""
from __future__ import annotations

from agent.models.intent import IntentResult

# Intent is a BEHAVIOUR switch, not a response label.
INTENT_KEYWORDS: dict[str, list[str]] = {
    "code_help": [
        "error", "bug", "exception", "traceback",
        "fix", "refactor", "optimize",
        "react", "python", "api",
    ],
    "planning": [
        "design", "architecture", "structure",
        "plan", "roadmap", "approach",
    ],
    "personal": [
        "remember", "remind", "note",
        "task", "todo", "schedule",
    ],
    "correction": [
        "no", "wrong", "incorrect",
        "dont", "don't", "stop",
    ],
}


class IntentClassifier:
    """Deterministic intent classifier.

    Replaceable: any implementation that returns ``IntentResult`` is valid.
    """

    def __init__(
        self,
        keywords: dict[str, list[str]] | None = None,
    ) -> None:
        self._keywords = keywords or INTENT_KEYWORDS

    def classify(self, text: str) -> IntentResult:
        """Classify raw text into an IntentResult.

        Steps:
        1. Score each intent by keyword overlap count.
        2. Normalise scores to [0, 1].
        3. Select dominant intent (highest score).
        4. Derive confidence from score distribution.
        """
        text_lower = text.lower()

        raw_scores: dict[str, int] = {}
        for intent, keywords in self._keywords.items():
            raw_scores[intent] = sum(1 for kw in keywords if kw in text_lower)

        total = sum(raw_scores.values()) or 1
        normalised: dict[str, float] = {
            k: round(v / total, 4) for k, v in raw_scores.items()
        }

        dominant = max(normalised, key=normalised.get)  # type: ignore[arg-type]
        top_score = normalised[dominant]

        # Confidence = how much the top intent separates from the rest.
        # If all intents score equally, confidence is low.
        runner_up = max(
            (v for k, v in normalised.items() if k != dominant), default=0.0
        )
        confidence = round(min(1.0, max(0.0, top_score - runner_up)), 4)

        return IntentResult(
            intent=dominant,
            scores=normalised,
            confidence=confidence,
        )

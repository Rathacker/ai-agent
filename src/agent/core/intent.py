# src/agent/core/intent.py
from typing import Dict


# Intent is a BEHAVIOR switch, not a response label
INTENT_KEYWORDS: Dict[str, list[str]] = {
    "code_help": [
        "error", "bug", "exception", "traceback",
        "fix", "refactor", "optimize",
        "react", "python", "api"
    ],
    "planning": [
        "design", "architecture", "structure",
        "plan", "roadmap", "approach"
    ],
    "personal": [
        "remember", "remind", "note",
        "task", "todo", "schedule"
    ],
    "correction": [
        "no", "wrong", "incorrect",
        "dont", "don't", "stop"
    ],
}


def classify_intent(text: str) -> Dict[str, object]:
    """
    Classify user input into a single dominant intent.

    This is intentionally rule-based:
    - deterministic
    - debuggable
    - replaceable later
    """
    text_l = text.lower()

    scores: Dict[str, int] = {k: 0 for k in INTENT_KEYWORDS}

    for intent, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in text_l:
                scores[intent] += 1

    # Choose the intent with the highest score
    intent = max(scores, key=scores.get)

    return {
        "intent": intent,
        "scores": scores,
    }

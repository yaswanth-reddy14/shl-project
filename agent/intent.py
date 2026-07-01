"""Deterministic intent detection.

Classifies the user's latest turn into an :class:`IntentType` using ordered
rules (no LLM). Order matters: refusal and comparison are checked before
refinement/recommendation because they are more specific signals.
"""

from __future__ import annotations

import logging
import re
from typing import List

from agent.refusal import RefusalEngine
from agent.schemas import ConversationState, IntentType
from agent.utils import normalize

logger = logging.getLogger(__name__)

_COMPARISON_PATTERNS = [
    r"\b(difference|differ|compare|comparison|versus|vs\.?)\b",
    r"what'?s the difference",
    r"how (do|does) .* differ",
    r"which is better",
    r"\b(a|is)\s+.*\s+or\s+.*\?",
]

_REFINEMENT_PATTERNS = [
    r"\b(actually|instead|rather)\b",
    r"\b(also|additionally)\b .*(add|include)",
    r"\b(add|include|append)\b",
    r"\b(remove|drop|delete|exclude|take out|get rid of)\b",
    r"\b(replace|swap|switch)\b",
    r"\b(shorter|longer|cheaper|faster)\b",
    r"\bcan you (also|add|remove|include|drop)\b",
]


class IntentDetector:
    """Rule-based classifier for the latest user turn."""

    def __init__(self, refusal_engine: RefusalEngine | None = None) -> None:
        self._refusal = refusal_engine or RefusalEngine()

    def detect(self, state: ConversationState) -> IntentType:
        """Return the intent for the conversation's latest user message."""

        message = state.latest_user_message
        text = normalize(message)
        if not text:
            return IntentType.UNKNOWN

        # 1. Refusal is highest priority — never act on out-of-scope input.
        if self._refusal.detect(message).should_refuse:
            return IntentType.REFUSAL

        # 2. Comparison — explicit "difference/compare/vs" phrasing.
        if self._matches(text, _COMPARISON_PATTERNS):
            return IntentType.COMPARISON

        # 3. Refinement — edit verbs, but only when a shortlist already exists.
        if state.previous_recommendations and self._matches(text, _REFINEMENT_PATTERNS):
            return IntentType.REFINEMENT

        # 4. Recommendation vs clarification depends on captured signal.
        if state.constraints.has_any_signal():
            return IntentType.RECOMMENDATION

        return IntentType.CLARIFICATION

    @staticmethod
    def _matches(text: str, patterns: List[str]) -> bool:
        return any(re.search(p, text) for p in patterns)

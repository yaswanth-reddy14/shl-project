"""Stateless conversation analyzer.

Every request carries the full history; this module reconstructs the working
context from scratch each turn (no server-side memory). It accumulates
constraints across all user turns so information volunteered out of order — or
corrected mid-conversation — is still captured.
"""

from __future__ import annotations

import logging
import re
from typing import List

from agent.constraints import ConstraintExtractor, merge_constraints
from agent.schemas import Constraints, ConversationState, Message
from agent.utils import normalize

logger = logging.getLogger(__name__)

_REFINEMENT_HINTS = ("actually", "instead", "add", "remove", "drop", "replace", "also", "without")


class ConversationAnalyzer:
    """Extracts a :class:`ConversationState` from a message history."""

    def __init__(self, documents: List[dict], extractor: ConstraintExtractor | None = None) -> None:
        self._extractor = extractor or ConstraintExtractor()
        # Catalogue names for detecting previously-recommended items in replies,
        # longest first so multi-word names match before their substrings.
        self._names = sorted((d["name"] for d in documents), key=len, reverse=True)

    def analyze(self, messages: List[Message]) -> ConversationState:
        """Build the full conversation state from ``messages``."""

        user_msgs = [m for m in messages if m.role == "user"]
        assistant_msgs = [m for m in messages if m.role == "assistant"]

        latest_user = user_msgs[-1].content if user_msgs else ""
        assistant_questions = [m.content for m in assistant_msgs if "?" in m.content]
        user_answers = [m.content for m in user_msgs[1:]] if len(user_msgs) > 1 else []

        constraints = self._accumulate_constraints(user_msgs)
        previous_recs = self._previous_recommendations(assistant_msgs)
        refinements = [m.content for m in user_msgs if self._looks_like_refinement(m.content)]

        return ConversationState(
            messages=messages,
            latest_user_message=latest_user,
            assistant_questions=assistant_questions,
            user_answers=user_answers,
            constraints=constraints,
            previous_recommendations=previous_recs,
            refinement_history=refinements,
            turn_count=len(messages),
        )

    # -- helpers --------------------------------------------------------------

    def _accumulate_constraints(self, user_msgs: List[Message]) -> Constraints:
        """Extract and merge constraints across all user turns."""

        accumulated = Constraints()
        for message in user_msgs:
            merge_constraints(accumulated, self._extractor.extract(message.content))
        return accumulated

    def _previous_recommendations(self, assistant_msgs: List[Message]) -> List[str]:
        """Catalogue names mentioned in prior assistant replies (order-preserved)."""

        found: List[str] = []
        seen: set[str] = set()
        for message in assistant_msgs:
            lowered = message.content.lower()
            for name in self._names:
                key = name.lower()
                if key in lowered and key not in seen:
                    seen.add(key)
                    found.append(name)
        return found

    @staticmethod
    def _looks_like_refinement(text: str) -> bool:
        lowered = normalize(text)
        return any(re.search(rf"\b{re.escape(h)}\b", lowered) for h in _REFINEMENT_HINTS)

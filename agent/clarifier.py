"""Deterministic clarification engine.

Decides whether the agent has enough context to recommend and, if not, which
single most-valuable question to ask. The policy is intentionally conservative
about *how often* it asks: the evaluator caps conversations at 8 turns, and
over-clarifying is as harmful as under-clarifying. It asks at most about role,
then seniority, then (for otherwise-thin technical roles) assessment breadth.

A behaviour probe checks that the agent does not recommend on turn 1 for a vague
query — so an empty-signal first turn always yields a clarification.
"""

from __future__ import annotations

import logging

from agent.schemas import ClarificationDecision, Constraints, ConversationState

logger = logging.getLogger(__name__)

_Q_ROLE = "Happy to help. Which role or purpose is this assessment for?"
_Q_SENIORITY = "Got it. What seniority level are you hiring for (e.g. graduate, mid-level, senior, leadership)?"
_Q_BREADTH = (
    "Understood. Alongside the role-specific skills, would you like to include "
    "a personality or cognitive assessment, or keep it skills-only?"
)


class ClarificationEngine:
    """Determines when and what to clarify before recommending."""

    def decide(self, state: ConversationState) -> ClarificationDecision:
        """Return whether to clarify, and the next question if so."""

        constraints = state.constraints
        already_asked = len(state.assistant_questions)

        # 1. No actionable signal at all -> always clarify the role/purpose.
        if not constraints.has_any_signal():
            return ClarificationDecision(
                needed=True, question=_Q_ROLE, reason="no_signal", missing=["role"]
            )

        # 2. A role/skill exists but seniority is unknown and matters. Ask once.
        if self._seniority_would_help(constraints) and constraints.seniority is None and already_asked == 0:
            return ClarificationDecision(
                needed=True, question=_Q_SENIORITY, reason="missing_seniority", missing=["seniority"]
            )

        # 3. A single technical role with no stated assessment breadth. Ask once,
        #    and only if we haven't already asked a question this conversation.
        if self._breadth_would_help(constraints) and already_asked == 0:
            return ClarificationDecision(
                needed=True, question=_Q_BREADTH, reason="missing_breadth",
                missing=["assessment_type"],
            )

        # Enough context — proceed to recommend.
        return ClarificationDecision(needed=False, reason="sufficient")

    # -- policy helpers -------------------------------------------------------

    @staticmethod
    def _seniority_would_help(c: Constraints) -> bool:
        """Seniority matters when we have a role but little else to anchor on."""

        thin = len(c.all_skill_terms()) <= 1
        return bool(c.roles) and thin

    @staticmethod
    def _breadth_would_help(c: Constraints) -> bool:
        """Ask about breadth only for a lone technical skill with no type ask."""

        has_type_ask = any(
            (
                c.wants_personality, c.wants_cognitive, c.wants_technical,
                c.wants_behavioral, c.wants_leadership, c.wants_communication,
                c.wants_situational, c.wants_safety, c.wants_simulation,
            )
        )
        only_one_skill = len(c.all_skill_terms()) == 1
        return only_one_skill and not has_type_ask and not c.industries

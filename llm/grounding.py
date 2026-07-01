"""Grounding layer: AgentDecision -> PromptContext.

The single gate between the catalogue and the LLM. It converts the deterministic
decision into a compact, de-duplicated, truncated context containing *only* the
documents the agent actually retrieved (recommendations or comparison targets).
The full catalogue is never exposed to Gemini.
"""

from __future__ import annotations

import logging
from typing import List

from agent.schemas import AgentDecision, IntentType
from llm.schemas import GroundedAssessment, PromptContext
from llm.utils import summarize_constraints

logger = logging.getLogger(__name__)


class GroundingLayer:
    """Builds a prompt-safe :class:`PromptContext` from an :class:`AgentDecision`."""

    def __init__(
        self,
        *,
        max_assessments: int = 10,
        description_limit: int = 300,
        language_cap: int = 6,
    ) -> None:
        self._max_assessments = max_assessments
        self._description_limit = description_limit
        self._language_cap = language_cap

    def build(self, decision: AgentDecision) -> PromptContext:
        """Prepare the grounded context for the LLM for this turn."""

        context = PromptContext(
            intent=decision.intent.value,
            conversation_summary=summarize_constraints(decision.constraints),
            metadata={
                "num_recommendations": len(decision.recommendations),
                "forced_include": list(decision.constraints.forced_include),
                "forced_exclude": list(decision.constraints.forced_exclude),
            },
        )

        if decision.intent is IntentType.REFUSAL and decision.refusal:
            context.refusal_category = (
                decision.refusal.category.value if decision.refusal.category else None
            )
            context.refusal_reason = decision.refusal.reason
            return context

        if decision.intent is IntentType.CLARIFICATION and decision.clarification:
            context.clarification_question = decision.clarification.question
            context.clarification_missing = list(decision.clarification.missing)
            return context

        if decision.intent is IntentType.COMPARISON and decision.comparison:
            context.comparison_targets = self._project_documents(
                [t for t in decision.comparison.targets]
            )
            return context

        # Recommendation / refinement: ground on the retrieved shortlist.
        context.grounded_assessments = self._project_scored(decision.recommendations)
        context.refinement_note = self._refinement_note(decision)
        return context

    # -- helpers --------------------------------------------------------------

    def _project_scored(self, scored) -> List[GroundedAssessment]:
        """De-duplicate by id, cap, and project scored docs to grounded views."""

        seen: set[str] = set()
        grounded: List[GroundedAssessment] = []
        for item in scored:
            doc = item.document
            if doc["id"] in seen:
                continue
            seen.add(doc["id"])
            grounded.append(
                GroundedAssessment.from_document(
                    doc,
                    matched_aspects=sorted(set(item.matched_aspects)),
                    description_limit=self._description_limit,
                    language_cap=self._language_cap,
                )
            )
            if len(grounded) >= self._max_assessments:
                break
        return grounded

    def _project_documents(self, documents: List[dict]) -> List[GroundedAssessment]:
        """Project raw catalogue documents (comparison targets) to grounded views."""

        seen: set[str] = set()
        grounded: List[GroundedAssessment] = []
        for doc in documents:
            if doc["id"] in seen:
                continue
            seen.add(doc["id"])
            grounded.append(
                GroundedAssessment.from_document(
                    doc,
                    description_limit=self._description_limit,
                    language_cap=self._language_cap,
                )
            )
        return grounded

    @staticmethod
    def _refinement_note(decision: AgentDecision) -> "str | None":
        if decision.intent is not IntentType.REFINEMENT:
            return None
        include = decision.constraints.forced_include
        exclude = decision.constraints.forced_exclude
        parts = []
        if include:
            parts.append("added: " + ", ".join(include))
        if exclude:
            parts.append("removed: " + ", ".join(exclude))
        return "; ".join(parts) if parts else "constraints updated"

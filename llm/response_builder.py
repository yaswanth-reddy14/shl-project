"""Response builder + grounded responder (orchestration facade).

``ResponseBuilder`` combines Gemini's *prose* with the *structured*
recommendations taken directly from retrieved documents — never parsing
assessment names or URLs out of the model output. ``GroundedResponder`` wires
grounding -> prompt -> LLM -> build so Phase 6B's ``/chat`` can call one method.

Guardrails enforced here:
* recommendations come only from ``PromptContext.grounded_assessments``;
* the reply text is stripped of any URLs the model may have written;
* comparison/clarification/refusal turns carry an empty recommendation list,
  matching the API contract (recommendations are populated only when the agent
  commits to a shortlist).
"""

from __future__ import annotations

import logging
from typing import Optional

from agent.schemas import AgentDecision, IntentType
from llm.gemini_client import LLMClient, LLMUnavailableError
from llm.grounding import GroundingLayer
from llm.prompts import build_prompt
from llm.schemas import FinalResponse, PromptContext
from llm.utils import finalize_reply, sanitize_reply

logger = logging.getLogger(__name__)

# Intents that commit to a shortlist (and therefore populate recommendations).
_SHORTLIST_INTENTS = {IntentType.RECOMMENDATION, IntentType.REFINEMENT}


class ResponseBuilder:
    """Assembles the final grounded response from decision + context + LLM text."""

    def build(self, decision: AgentDecision, context: PromptContext, llm_text: str) -> FinalResponse:
        reply = sanitize_reply(llm_text)

        recommendations = []
        if decision.intent in _SHORTLIST_INTENTS:
            # Authoritative source of names/URLs: the retrieved documents only.
            recommendations = [a.to_recommendation() for a in context.grounded_assessments]

        # Reply finalization: when a shortlist is present, a truncated final
        # sentence is dropped and closed with the recommendation pointer. On a
        # comparison turn (no shortlist) an objectively-incomplete trailing
        # sentence is removed with nothing appended (never invent content).
        # Clarification and refusal replies are left exactly as produced.
        if recommendations:
            reply = finalize_reply(reply)
        elif decision.intent is IntentType.COMPARISON:
            reply = finalize_reply(reply, completion=None)

        return FinalResponse(
            reply=reply,
            recommendations=recommendations,
            end_of_conversation=decision.end_of_conversation,
        )


class GroundedResponder:
    """Facade: turn an :class:`AgentDecision` into a grounded :class:`FinalResponse`."""

    def __init__(
        self,
        llm_client: LLMClient,
        grounding: Optional[GroundingLayer] = None,
        builder: Optional[ResponseBuilder] = None,
    ) -> None:
        self._llm = llm_client
        self._grounding = grounding or GroundingLayer()
        self._builder = builder or ResponseBuilder()

    def respond(self, decision: AgentDecision) -> FinalResponse:
        """Full grounded generation for one turn."""

        context = self._grounding.build(decision)
        system, user = build_prompt(context)

        try:
            llm_text = self._llm.generate(system, user)
        except LLMUnavailableError:
            logger.exception("LLM unavailable; using deterministic fallback reply.")
            llm_text = _fallback_reply(context)

        return self._builder.build(decision, context, llm_text)


def _fallback_reply(context: PromptContext) -> str:
    """Deterministic, catalogue-grounded reply used if the LLM is unavailable.

    Keeps the service functional (and still schema-correct) even when Gemini
    cannot be reached — the structured recommendations are unaffected because
    they never depended on the model.
    """

    if context.intent == "refusal":
        return (
            "I can only help with selecting SHL assessments, so I can't assist "
            "with that. Tell me about the role you're hiring for and I'll suggest "
            "suitable assessments."
        )
    if context.intent == "clarification":
        return context.clarification_question or "Could you tell me more about the role?"
    if context.intent == "comparison":
        names = ", ".join(a.name for a in context.comparison_targets)
        return f"Here is a comparison of {names} based on their catalogue details."
    if context.grounded_assessments:
        names = ", ".join(a.name for a in context.grounded_assessments)
        return f"Based on your needs, these SHL assessments fit: {names}."
    return (
        "I couldn't find a suitable SHL assessment for that specific request. "
        "Could you share more detail about the role or skills?"
    )

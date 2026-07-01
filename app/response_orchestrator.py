"""Response orchestration layer.

Owns the end-to-end turn pipeline so the web layer (Phase 6B's FastAPI route)
stays a thin adapter: validate request -> call the orchestrator -> serialize.
No business logic lives in FastAPI.

Pipeline (each component is unchanged; this class only sequences them):

    messages
        -> AgentRouter.decide         (internally: ConversationAnalyzer + engines)
        -> GroundedResponder.respond   (internally: GroundingLayer + prompts + LLM)
        -> ResponseBuilder             (inside GroundedResponder)
        -> FinalResponse

Resilience is the orchestrator's second job: retriever/router/grounding/LLM
failures never crash the caller. Each stage is guarded and degrades to a
schema-valid :class:`FinalResponse`, preferring a catalogue-grounded fallback
(recommendations straight from the deterministic decision) over an empty one.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import List, Optional, Sequence

from agent.router import AgentRouter
from agent.planner import RetrievalMode
from agent.schemas import AgentDecision, IntentType, Message
from llm.gemini_client import GeminiClient, LLMClient
from llm.grounding import GroundingLayer
from llm.response_builder import GroundedResponder, ResponseBuilder
from llm.schemas import FinalResponse
from vectorstore.retriever import DEFAULT_INDEX, DEFAULT_METADATA

logger = logging.getLogger(__name__)

_MAX_RECOMMENDATIONS = 10

_GENERIC_FALLBACK = (
    "Sorry — I hit a problem handling that. Could you briefly restate the role "
    "or skills you're hiring for, and I'll suggest suitable SHL assessments?"
)
_EMPTY_INPUT_REPLY = (
    "Tell me about the role you're hiring for and I'll recommend suitable SHL "
    "assessments."
)


class ResponseOrchestrator:
    """Coordinates the reasoning + grounding + generation pipeline for one turn."""

    def __init__(self, router: AgentRouter, responder: GroundedResponder) -> None:
        self._router = router
        self._responder = responder

    # -- construction ---------------------------------------------------------

    @classmethod
    def load(
        cls,
        *,
        llm_client: Optional[LLMClient] = None,
        index_path: Path = DEFAULT_INDEX,
        metadata_path: Path = DEFAULT_METADATA,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = _MAX_RECOMMENDATIONS,
        grounding: Optional[GroundingLayer] = None,
    ) -> "ResponseOrchestrator":
        """Build a fully-wired orchestrator from persisted artifacts.

        ``llm_client`` is injectable so tests / no-key environments can supply a
        stub; by default a :class:`GeminiClient` is used.
        """

        router = AgentRouter.load(index_path=index_path, metadata_path=metadata_path, mode=mode, top_k=top_k)
        responder = GroundedResponder(
            llm_client or GeminiClient(),
            grounding or GroundingLayer(max_assessments=top_k),
            ResponseBuilder(),
        )
        logger.info("ResponseOrchestrator ready (mode=%s, top_k=%d)", mode.value, top_k)
        return cls(router, responder)

    # -- main entry point -----------------------------------------------------

    def orchestrate(self, messages: Sequence[object], request_id: str = "-") -> FinalResponse:
        """Run the full pipeline for a conversation history.

        Accepts :class:`Message` objects or dict/duck-typed items with ``role``
        and ``content``. Always returns a schema-valid :class:`FinalResponse`.
        ``request_id`` correlates the per-stage latency logs.
        """

        start = time.perf_counter()
        normalized = self._normalize(messages)
        if not any(m.role == "user" and m.content.strip() for m in normalized):
            return FinalResponse(reply=_EMPTY_INPUT_REPLY, recommendations=[], end_of_conversation=False)

        # Stage 1: deterministic decision (analysis + routing + retrieval).
        stage1 = time.perf_counter()
        try:
            decision = self._router.decide(normalized)
        except Exception:  # noqa: BLE001 - never leak an exception to the caller
            logger.exception("[%s] router/retrieval stage failed; generic fallback.", request_id)
            return self._generic_fallback()
        retrieval_ms = (time.perf_counter() - stage1) * 1000

        # Stage 2: grounded generation. GroundedResponder already absorbs LLM
        # unavailability/timeouts; here we guard everything else and, if it
        # fails, still return the catalogue-grounded decision.
        stage2 = time.perf_counter()
        try:
            response = self._responder.respond(decision)
        except Exception:  # noqa: BLE001
            logger.exception("[%s] grounding/generation stage failed; decision fallback.", request_id)
            response = self._decision_fallback(decision)
        llm_ms = (time.perf_counter() - stage2) * 1000

        logger.info(
            "[%s] intent=%s recs=%d retrieval_ms=%.0f llm_ms=%.0f total_ms=%.0f",
            request_id, decision.intent.value, len(response.recommendations),
            retrieval_ms, llm_ms, (time.perf_counter() - start) * 1000,
        )
        return response

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _normalize(messages: Sequence[object]) -> List[Message]:
        """Coerce assorted message shapes into a list of :class:`Message`."""

        normalized: List[Message] = []
        for item in messages or []:
            if isinstance(item, Message):
                normalized.append(item)
            elif isinstance(item, dict):
                normalized.append(Message(role=str(item.get("role", "")), content=str(item.get("content", ""))))
            else:  # duck-typed (e.g. a Pydantic model with role/content)
                normalized.append(Message(role=str(getattr(item, "role", "")), content=str(getattr(item, "content", ""))))
        return normalized

    def _decision_fallback(self, decision: AgentDecision) -> FinalResponse:
        """Schema-valid response built directly from the decision (no LLM).

        Preserves catalogue-grounded recommendations even if the grounding /
        generation path fails, so a shortlist is still delivered.
        """

        recommendations: List[dict] = []
        if decision.intent in {IntentType.RECOMMENDATION, IntentType.REFINEMENT}:
            seen: set[str] = set()
            for item in decision.recommendations:
                if item.id in seen:
                    continue
                seen.add(item.id)
                meta = item.document.get("metadata", {})
                recommendations.append(
                    {"name": item.name, "url": item.url, "test_type": meta.get("test_type", "")}
                )
                if len(recommendations) >= _MAX_RECOMMENDATIONS:
                    break

        return FinalResponse(
            reply=self._deterministic_reply(decision, recommendations),
            recommendations=recommendations,
            end_of_conversation=decision.end_of_conversation,
        )

    @staticmethod
    def _deterministic_reply(decision: AgentDecision, recommendations: List[dict]) -> str:
        if decision.intent is IntentType.REFUSAL:
            return (
                "I can only help with selecting SHL assessments. Tell me about the "
                "role you're hiring for and I'll suggest suitable assessments."
            )
        if decision.intent is IntentType.CLARIFICATION and decision.clarification:
            return decision.clarification.question or _EMPTY_INPUT_REPLY
        if recommendations:
            names = ", ".join(r["name"] for r in recommendations)
            return f"Based on your requirements, these SHL assessments fit: {names}."
        return _GENERIC_FALLBACK

    @staticmethod
    def _generic_fallback() -> FinalResponse:
        return FinalResponse(reply=_GENERIC_FALLBACK, recommendations=[], end_of_conversation=False)

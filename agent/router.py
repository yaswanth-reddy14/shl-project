"""Agent router — the deterministic decision core.

Given a stateless message history, it decides the single action for this turn
and, when recommending, produces a grounded shortlist. It composes every engine
(analyzer, intent, refusal, clarifier, refiner, comparer, planner) via
dependency injection and returns a structured :class:`AgentDecision`. Phase 6
turns that decision into a natural-language reply and the API payload; no LLM is
used here.

Pipeline order (most specific first):
    refuse -> compare -> refine -> clarify -> recommend
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List

from agent.clarifier import ClarificationEngine
from agent.comparer import ComparisonEngine
from agent.constraints import ConstraintExtractor
from agent.conversation import ConversationAnalyzer
from agent.intent import IntentDetector
from agent.planner import MultiAspectPlanner, RetrievalMode
from agent.refiner import RefinementEngine
from agent.refusal import RefusalEngine
from agent.schemas import AgentDecision, ConversationState, IntentType, Message
from agent.utils import normalize
from vectorstore.bm25 import BM25Index
from vectorstore.retriever import DEFAULT_INDEX, DEFAULT_METADATA, Retriever

logger = logging.getLogger(__name__)

_CONFIRMATION_PATTERNS = [
    r"\b(perfect|great|thanks|thank you|confirmed|confirm|that'?s (good|it|what we need|great)|"
    r"looks good|sounds good|lock(ing)? it in|locked in|go with|that works|good two-stage)\b",
]

_DEFAULT_TOP_K = 10


class AgentRouter:
    """Routes one conversation turn to a deterministic decision."""

    def __init__(
        self,
        analyzer: ConversationAnalyzer,
        intent_detector: IntentDetector,
        refusal_engine: RefusalEngine,
        clarifier: ClarificationEngine,
        refiner: RefinementEngine,
        comparer: ComparisonEngine,
        planner: MultiAspectPlanner,
        *,
        top_k: int = _DEFAULT_TOP_K,
        mode: RetrievalMode = RetrievalMode.HYBRID,
    ) -> None:
        self._analyzer = analyzer
        self._intent = intent_detector
        self._refusal = refusal_engine
        self._clarifier = clarifier
        self._refiner = refiner
        self._comparer = comparer
        self._planner = planner
        self._top_k = top_k
        self._mode = mode

    # -- construction ---------------------------------------------------------

    @classmethod
    def load(
        cls,
        index_path: Path = DEFAULT_INDEX,
        metadata_path: Path = DEFAULT_METADATA,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = _DEFAULT_TOP_K,
    ) -> "AgentRouter":
        """Build a fully-wired router from persisted vector artifacts."""

        retriever = Retriever.load(index_path=index_path, metadata_path=metadata_path)
        documents = retriever.documents
        bm25 = BM25Index(documents)
        extractor = ConstraintExtractor()
        comparer = ComparisonEngine(documents)

        return cls(
            analyzer=ConversationAnalyzer(documents, extractor),
            intent_detector=IntentDetector(RefusalEngine()),
            refusal_engine=RefusalEngine(),
            clarifier=ClarificationEngine(),
            refiner=RefinementEngine(extractor, name_resolver=comparer.resolve_name),
            comparer=comparer,
            planner=MultiAspectPlanner(retriever, bm25, documents),
            mode=mode,
            top_k=top_k,
        )

    # -- main entry point -----------------------------------------------------

    def decide(self, messages: List[Message]) -> AgentDecision:
        """Return the structured decision for the latest turn."""

        state = self._analyzer.analyze(messages)
        intent = self._intent.detect(state)
        logger.debug("Intent=%s constraints=%s", intent, state.constraints.to_dict())

        if intent is IntentType.REFUSAL:
            return AgentDecision(
                intent=intent,
                constraints=state.constraints,
                refusal=self._refusal.detect(state.latest_user_message),
            )

        if intent is IntentType.COMPARISON:
            comparison = self._comparer.detect(state.latest_user_message)
            # A comparison with resolvable targets is answered without a new
            # shortlist; if targets can't be resolved, fall back to recommending.
            if comparison.is_comparison and comparison.targets:
                return AgentDecision(
                    intent=intent, constraints=state.constraints, comparison=comparison
                )

        if intent is IntentType.REFINEMENT:
            self._refiner.apply(state.constraints, state.latest_user_message)
            return self._recommend(state, intent)

        if intent is IntentType.CLARIFICATION or self._should_clarify(state):
            clarification = self._clarifier.decide(state)
            if clarification.needed:
                return AgentDecision(
                    intent=IntentType.CLARIFICATION,
                    constraints=state.constraints,
                    clarification=clarification,
                )

        return self._recommend(state, IntentType.RECOMMENDATION)

    # -- helpers --------------------------------------------------------------

    def _should_clarify(self, state: ConversationState) -> bool:
        """Recommendation intent still defers to the clarifier's gate."""

        return self._clarifier.decide(state).needed

    def _recommend(self, state: ConversationState, intent: IntentType) -> AgentDecision:
        recommendations = self._planner.retrieve(
            state.constraints, mode=self._mode, top_k=self._top_k
        )
        return AgentDecision(
            intent=intent,
            constraints=state.constraints,
            recommendations=recommendations,
            end_of_conversation=self._is_confirmation(state.latest_user_message)
            and bool(recommendations),
        )

    @staticmethod
    def _is_confirmation(message: str) -> bool:
        text = normalize(message)
        return any(re.search(p, text) for p in _CONFIRMATION_PATTERNS)

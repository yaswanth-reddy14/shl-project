"""Dependency wiring for the API layer.

Builds the (heavyweight) :class:`ResponseOrchestrator` once and caches it, so the
embedding model and FAISS index are loaded a single time and reused across every
request — never rebuilt per call. The route depends on ``get_orchestrator`` so
tests can override it with a stub-backed orchestrator.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from app.config import get_settings
from app.response_orchestrator import ResponseOrchestrator
from llm.gemini_client import GeminiClient
from llm.schemas import GenerationConfig

logger = logging.getLogger(__name__)


@lru_cache
def get_orchestrator() -> ResponseOrchestrator:
    """Return the process-wide orchestrator, constructing it on first use."""

    settings = get_settings()
    logger.info("Constructing ResponseOrchestrator (model + index load)…")
    llm_client = GeminiClient(
        api_key=settings.gemini_api_key or None,
        config=GenerationConfig(model=settings.gemini_model),
    )
    return ResponseOrchestrator.load(llm_client=llm_client, top_k=settings.retrieval_top_k)

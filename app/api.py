"""HTTP route definitions.

Routes are grouped on an ``APIRouter`` rather than being attached directly to
the app. This keeps ``main.py`` focused on application assembly (wiring,
middleware, lifecycle) and lets routes be tested or mounted independently.

The route handlers are deliberately thin: they validate input (via Pydantic),
delegate all business logic to the :class:`ResponseOrchestrator`, and serialize
the result to the fixed API schema. No reasoning, retrieval, or LLM logic here.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Request

from app.dependencies import get_orchestrator
from app.response_orchestrator import ResponseOrchestrator
from app.schemas import ChatRequest, ChatResponse, HealthResponse, Recommendation

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    """Liveness/readiness probe.

    Returns a fixed ``{"status": "ok"}`` payload with HTTP 200 so hosting
    platforms and the evaluator's harness can confirm the service is awake.
    This endpoint performs no heavy work so it stays fast even during cold
    starts.
    """

    return HealthResponse(status="ok")


@router.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(
    request: ChatRequest,
    http_request: Request,
    orchestrator: ResponseOrchestrator = Depends(get_orchestrator),
) -> ChatResponse:
    """Stateless conversational endpoint.

    The full conversation history arrives in every call; the service stores no
    per-conversation state. All reasoning, retrieval, grounding, and generation
    are delegated to the orchestrator. Recommendations always originate from
    grounded catalogue objects — never parsed from model output.
    """

    request_id = getattr(http_request.state, "request_id", "-")
    result = orchestrator.orchestrate(request.messages, request_id=request_id)

    return ChatResponse(
        reply=result.reply,
        recommendations=[Recommendation(**item) for item in result.recommendations],
        end_of_conversation=result.end_of_conversation,
    )

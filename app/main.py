"""Application entry point.

Builds and configures the FastAPI application. Assembly is done inside a
``create_app`` factory so tests can construct isolated app instances and so the
wiring is explicit. The app layer stays thin: it adds request-id/latency
middleware and warms the orchestrator at startup, then delegates all work to the
route handlers and the orchestrator.
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.api import router
from app.config import get_settings
from app.dependencies import get_orchestrator

logger = logging.getLogger(__name__)


def _configure_logging(log_level: str) -> None:
    """Configure root logging once, at application construction time."""

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """Warm heavyweight singletons before the first request.

    Loading the embedding model + FAISS index at startup (not on the first
    request) keeps request latency predictable and lets ``/health`` gate real
    readiness during cold starts.
    """

    app.state.orchestrator = None
    try:
        app.state.orchestrator = get_orchestrator()
        logger.info("Startup warm-up complete: orchestrator ready.")
    except Exception:  # noqa: BLE001 - never block startup on warm-up failure
        logger.exception("Startup warm-up failed; retrieval is unavailable.")
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""

    settings = get_settings()
    _configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Conversational agent that recommends SHL assessments.",
        lifespan=_lifespan,
    )

    @app.middleware("http")
    async def _request_context(request: Request, call_next):
        """Attach a request id and log overall latency for every request."""

        request_id = uuid.uuid4().hex[:8]
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "[%s] %s %s -> %d (%.0f ms)",
            request_id, request.method, request.url.path, response.status_code, elapsed_ms,
        )
        return response

    app.include_router(router)
    logger.info("%s v%s initialized", settings.app_name, settings.app_version)
    return app


app = create_app()

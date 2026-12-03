"""Shared pytest fixtures.

A single stub-backed orchestrator loads the model and index once per session.
The FastAPI app uses it during startup and for all requests.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.response_orchestrator import ResponseOrchestrator
from llm.gemini_client import StubLLMClient


@pytest.fixture(scope="session")
def stub_orchestrator() -> ResponseOrchestrator:
    """Fully-loaded orchestrator wired to a deterministic offline LLM."""

    return ResponseOrchestrator.load(llm_client=StubLLMClient())


@pytest.fixture()
def client(stub_orchestrator, monkeypatch):
    """A TestClient whose orchestrator is the session stub."""

    import app.main as main_mod

    monkeypatch.setattr(main_mod, "get_orchestrator", lambda: stub_orchestrator)
    app = main_mod.create_app()

    with TestClient(app) as test_client:
        yield test_client

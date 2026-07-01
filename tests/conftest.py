"""Shared pytest fixtures.

A single stub-backed orchestrator is built once per session (one model + index
load) and reused. The FastAPI app under test is patched so both the startup
warm-up and the route dependency resolve to this stub — no real Gemini key or
network is required, and the heavyweight artifacts load exactly once.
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

    import app.dependencies as deps
    import app.main as main_mod

    # Startup warm-up and the DI dependency both resolve to the stub.
    monkeypatch.setattr(main_mod, "get_orchestrator", lambda: stub_orchestrator)
    app = main_mod.create_app()
    app.dependency_overrides[deps.get_orchestrator] = lambda: stub_orchestrator

    with TestClient(app) as test_client:
        yield test_client

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import main
from llm.gemini_client import GeminiClient, LLMUnavailableError


def test_root_redirects_to_interactive_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_failed_retrieval_startup_is_unready(monkeypatch):
    load = Mock(side_effect=FileNotFoundError("internal artifact path"))
    monkeypatch.setattr(main, "get_orchestrator", load)
    with TestClient(main.create_app()) as client:
        health = client.get("/health")
        chat = client.post("/chat", json={"messages": [{"role": "user", "content": "Java developer"}]})
        assert client.get("/docs").status_code == 200
    assert health.status_code == chat.status_code == 503
    assert health.json() == chat.json() == {"detail": "Assessment retrieval is unavailable."}
    load.assert_called_once()


def test_gemini_rest_separates_instructions_and_discards_thought_parts(monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {
        "candidates": [{"content": {"parts": [{"text": "private reasoning", "thought": True}, {"text": "Reply"}]}}]
    }
    post = Mock(return_value=response)
    monkeypatch.setattr("llm.gemini_client.requests.post", post)

    result = GeminiClient(api_key="test-only").generate("System instruction", "User input")

    assert result == "Reply"
    assert post.call_args.args[0].endswith("/models/gemini-3.5-flash-lite:generateContent")
    options = post.call_args.kwargs
    assert options["headers"] == {"x-goog-api-key": "test-only"}
    assert options["allow_redirects"] is False
    assert options["json"]["systemInstruction"] == {"parts": [{"text": "System instruction"}]}
    assert options["json"]["contents"] == [{"role": "user", "parts": [{"text": "User input"}]}]


def test_gemini_rejects_invalid_credentials_without_retrying(monkeypatch):
    post = Mock(return_value=Mock(status_code=401))
    monkeypatch.setattr("llm.gemini_client.requests.post", post)
    with pytest.raises(LLMUnavailableError, match="rejected"):
        GeminiClient(api_key="test-only").generate("System instruction", "User input")
    post.assert_called_once()

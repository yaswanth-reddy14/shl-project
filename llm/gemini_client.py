"""Gemini client with retry, timeout, and structured logging.

Defines a small ``LLMClient`` protocol so the rest of the layer depends on an
abstraction. ``GeminiClient`` uses the Gemini REST API and
``StubLLMClient`` supports offline validation.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Protocol
from urllib.parse import quote

import requests

from llm.schemas import GenerationConfig

logger = logging.getLogger(__name__)


class LLMUnavailableError(RuntimeError):
    """Raised when generation cannot be performed (config or transport error)."""


class LLMClient(Protocol):
    """Minimal generation interface the rest of the layer depends on."""

    def generate(self, system_instruction: str, user_prompt: str) -> str:
        ...


class GeminiClient:
    """Google Gemini implementation of :class:`LLMClient`."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[GenerationConfig] = None,
    ) -> None:
        self._config = config or GenerationConfig()
        self._api_key = api_key or os.getenv("GEMINI_API_KEY")

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def generate(self, system_instruction: str, user_prompt: str) -> str:
        """Generate text with bounded retries for temporary provider failures."""
        if not self._api_key:
            raise LLMUnavailableError(
                "GEMINI_API_KEY is not set; cannot call Gemini. Set it in the "
                "environment or inject a different LLMClient."
            )
        model = quote(self._config.model.removeprefix("models/"), safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system_instruction}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self._config.temperature,
                "topP": self._config.top_p,
                "maxOutputTokens": self._config.max_output_tokens,
            },
        }

        for attempt in range(1, self._config.max_retries + 2):
            try:
                response = requests.post(
                    url,
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                    timeout=self._config.timeout_seconds,
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError) as exc:
                logger.warning("Gemini attempt %d failed with %s", attempt, type(exc).__name__)
            else:
                if response.status_code == 200:
                    try:
                        candidates = response.json().get("candidates") or []
                        parts = candidates[0]["content"]["parts"]
                        text = "".join(
                            part.get("text", "") for part in parts if not part.get("thought")
                        ).strip()
                    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                        raise LLMUnavailableError("Gemini did not return a text response.") from None
                    if not text:
                        raise LLMUnavailableError("Gemini did not return a text response.")
                    logger.info("Gemini generation ok (attempt %d, %d chars)", attempt, len(text))
                    return text
                logger.warning("Gemini attempt %d returned HTTP %d", attempt, response.status_code)
                if response.status_code != 429 and response.status_code < 500:
                    raise LLMUnavailableError("Gemini rejected the generation request.")
            if attempt <= self._config.max_retries:
                time.sleep(1.5 ** attempt)

        raise LLMUnavailableError("Gemini generation failed after retries.")


class StubLLMClient:
    """Deterministic offline client for tests and no-key environments.

    Produces a plausible, grounded-looking reply derived from the prompt so the
    end-to-end pipeline (grounding -> prompt -> build) can be validated without a
    network call or API key. It never fabricates catalogue data — it only echoes
    a fixed template.
    """

    def __init__(self, canned: Optional[str] = None) -> None:
        self._canned = canned

    def generate(self, system_instruction: str, user_prompt: str) -> str:
        if self._canned is not None:
            return self._canned
        head = user_prompt.strip().splitlines()[0] if user_prompt.strip() else ""
        return (
            "Here is a grounded response based only on the supplied SHL context. "
            f"({head[:80]})"
        )

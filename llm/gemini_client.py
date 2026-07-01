"""Gemini client with retry, timeout, and structured logging.

Defines a small ``LLMClient`` protocol so the rest of the layer depends on an
abstraction, not the SDK — this keeps generation testable (inject a fake) and
makes swapping providers trivial. ``GeminiClient`` is the production
implementation targeting Gemini 2.5 Flash; ``StubLLMClient`` is a deterministic
double for offline validation.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Protocol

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
        self._model = None  # lazily constructed on first use

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if not self._api_key:
            raise LLMUnavailableError(
                "GEMINI_API_KEY is not set; cannot call Gemini. Set it in the "
                "environment or inject a different LLMClient."
            )
        try:
            import google.generativeai as genai
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise LLMUnavailableError("google-generativeai is not installed.") from exc

        genai.configure(api_key=self._api_key)
        self._model = genai.GenerativeModel(
            model_name=self._config.model,
            generation_config={
                "temperature": self._config.temperature,
                "top_p": self._config.top_p,
                "max_output_tokens": self._config.max_output_tokens,
            },
        )
        return self._model

    def generate(self, system_instruction: str, user_prompt: str) -> str:
        """Generate text with retry/backoff. Raises on unrecoverable failure."""

        model = self._ensure_model()
        # System instruction is prepended; the SDK also supports a dedicated
        # system_instruction arg, but prepending keeps us portable across SDK
        # versions and still binds the rules to every call.
        full_prompt = f"{system_instruction}\n\n---\n\n{user_prompt}"

        last_error: Optional[Exception] = None
        for attempt in range(1, self._config.max_retries + 2):
            try:
                response = model.generate_content(
                    full_prompt,
                    request_options={"timeout": self._config.timeout_seconds},
                )
                text = getattr(response, "text", "") or ""
                if not text.strip():
                    raise LLMUnavailableError("Gemini returned an empty response.")
                logger.info("Gemini generation ok (attempt %d, %d chars)", attempt, len(text))
                return text.strip()
            except Exception as exc:  # noqa: BLE001 - retry any transient failure
                last_error = exc
                wait = 1.5 ** attempt
                logger.warning("Gemini attempt %d failed: %s", attempt, exc)
                if attempt <= self._config.max_retries:
                    time.sleep(wait)

        raise LLMUnavailableError(f"Gemini generation failed after retries: {last_error}")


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

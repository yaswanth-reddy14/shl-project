"""Pydantic schemas for the public API contract.

These models define the exact request/response shapes the automated evaluator
depends on. The shapes are contractual — the assignment states the schema is
non-negotiable — so these classes are the single source of truth for I/O and are
reused by the route handlers to guarantee compliance.

Request models use ``extra="forbid"`` so malformed payloads (unknown fields) are
rejected with HTTP 422 rather than silently ignored.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class HealthResponse(BaseModel):
    """Readiness response for ``GET /health``."""

    status: str = Field(default="ok", description="Service readiness marker.")


class ChatMessage(BaseModel):
    """A single conversation turn in the request history."""

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant", "system"]
    content: str

    @field_validator("content")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("content must be a non-empty string")
        return value


class ChatRequest(BaseModel):
    """Body for ``POST /chat``. The API is stateless: the full history is sent."""

    model_config = ConfigDict(extra="forbid")

    messages: List[ChatMessage] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _require_user_turn(self) -> "ChatRequest":
        if not any(m.role == "user" for m in self.messages):
            raise ValueError("conversation must contain at least one user message")
        return self


class Recommendation(BaseModel):
    """One recommended assessment. Fields are fixed by the assignment schema."""

    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    """Response for ``POST /chat`` — must match the assignment schema exactly."""

    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list)
    end_of_conversation: bool = False

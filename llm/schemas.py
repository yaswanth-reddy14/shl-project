"""Typed models for the grounding + generation layer.

``GroundedAssessment`` is the *only* representation of catalogue data that ever
reaches a prompt — a deliberately narrow, display-safe projection of a retrieved
document. ``PromptContext`` is the complete, self-contained context handed to
prompt construction; if a fact is not in here, Gemini cannot ground on it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class GroundedAssessment:
    """A retrieved assessment, projected to the fields safe to show/ground on."""

    id: str
    name: str
    url: str
    test_type: str
    categories: List[str]
    duration_label: str
    job_levels: List[str]
    languages: List[str]
    remote_support: bool
    adaptive: bool
    description: str
    matched_aspects: List[str] = field(default_factory=list)

    @classmethod
    def from_document(
        cls,
        document: dict,
        *,
        matched_aspects: Optional[List[str]] = None,
        description_limit: int = 300,
        language_cap: int = 6,
    ) -> "GroundedAssessment":
        """Project a retrieval document into a truncated, prompt-safe view."""

        meta = document.get("metadata", {})
        # Prefer the clean catalogue description carried in metadata.
        raw_desc = _first_nonempty(meta.get("description"), document.get("description"))
        languages = meta.get("languages", [])[:language_cap]

        return cls(
            id=document["id"],
            name=document["name"],
            url=document["url"],
            test_type=meta.get("test_type", ""),
            categories=meta.get("categories", []),
            duration_label=meta.get("duration_label", "") or "Variable",
            job_levels=meta.get("job_levels", []),
            languages=languages,
            remote_support=bool(meta.get("remote_support")),
            adaptive=bool(meta.get("adaptive")),
            description=_truncate(raw_desc, description_limit),
            matched_aspects=matched_aspects or [],
        )

    def to_recommendation(self) -> dict:
        """The API-shaped recommendation object (name, url, test_type)."""

        return {"name": self.name, "url": self.url, "test_type": self.test_type}


@dataclass
class PromptContext:
    """Everything the prompt layer is allowed to use for one turn."""

    intent: str
    conversation_summary: str
    grounded_assessments: List[GroundedAssessment] = field(default_factory=list)
    comparison_targets: List[GroundedAssessment] = field(default_factory=list)
    clarification_question: Optional[str] = None
    clarification_missing: List[str] = field(default_factory=list)
    refinement_note: Optional[str] = None
    refusal_category: Optional[str] = None
    refusal_reason: Optional[str] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class FinalResponse:
    """The grounded result Phase 6B will serialize to the API contract."""

    reply: str
    recommendations: List[dict] = field(default_factory=list)
    end_of_conversation: bool = False


@dataclass
class GenerationConfig:
    """Configurable Gemini generation parameters."""

    model: str = "gemini-2.5-flash"
    temperature: float = 0.3
    top_p: float = 0.9
    # gemini-2.5-flash is a *thinking* model: its internal reasoning tokens are
    # drawn from this same budget. At 600 the answer was frequently truncated
    # mid-sentence (finish_reason=MAX_TOKENS). Replies are capped to ~120 words
    # by the prompt, so a larger ceiling leaves ample room for reasoning + a
    # complete answer without changing reply length or cost in practice.
    max_output_tokens: int = 2048
    timeout_seconds: int = 25
    max_retries: int = 2


def _truncate(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip() + "…"


def _first_nonempty(*values: Optional[str]) -> str:
    for value in values:
        if value and value.strip():
            return value.strip()
    return ""

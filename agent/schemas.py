"""Strongly-typed models for the agent reasoning layer.

Dataclasses (not Pydantic) are used deliberately: these are internal, trusted,
high-frequency objects that need no runtime coercion — the API-boundary
validation lives in ``app/schemas.py`` (later phase). Keeping them as plain
dataclasses keeps the reasoning layer fast and dependency-light.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class IntentType(str, Enum):
    """What the user's latest turn is asking the agent to do."""

    CLARIFICATION = "clarification"   # too vague; agent must ask before acting
    RECOMMENDATION = "recommendation"  # enough context to produce a shortlist
    REFINEMENT = "refinement"          # amend an existing shortlist
    COMPARISON = "comparison"          # compare named assessments
    REFUSAL = "refusal"                # out of scope / injection / advice
    UNKNOWN = "unknown"


class RefusalCategory(str, Enum):
    """Why a request is refused."""

    PROMPT_INJECTION = "prompt_injection"
    LEGAL = "legal_advice"
    MEDICAL = "medical_advice"
    POLITICAL = "political"
    GENERAL_HIRING_ADVICE = "general_hiring_advice"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass
class Message:
    """A single conversation turn."""

    role: str
    content: str


@dataclass
class Constraints:
    """Structured, accumulated understanding of the hiring need.

    Populated additively across all user turns (the API is stateless, so this is
    rebuilt from the full history each request). Boolean flags capture explicit
    *assessment-type* asks; list fields capture concrete entities.
    """

    roles: List[str] = field(default_factory=list)
    skills: List[str] = field(default_factory=list)
    programming_languages: List[str] = field(default_factory=list)
    frameworks: List[str] = field(default_factory=list)
    databases: List[str] = field(default_factory=list)
    cloud_platforms: List[str] = field(default_factory=list)
    industries: List[str] = field(default_factory=list)
    spoken_languages: List[str] = field(default_factory=list)

    seniority: Optional[str] = None
    experience_years: Optional[int] = None
    team_size: Optional[int] = None
    remote: Optional[bool] = None

    # Explicit assessment-type requests.
    wants_personality: bool = False
    wants_cognitive: bool = False
    wants_technical: bool = False
    wants_behavioral: bool = False
    wants_leadership: bool = False
    wants_communication: bool = False
    wants_situational: bool = False
    wants_safety: bool = False
    wants_simulation: bool = False

    # Refinement directives (populated by the refiner).
    forced_include: List[str] = field(default_factory=list)
    forced_exclude: List[str] = field(default_factory=list)

    def all_skill_terms(self) -> List[str]:
        """Every concrete technical/skill entity, de-duplicated in order."""

        seen: set[str] = set()
        out: List[str] = []
        for group in (
            self.programming_languages,
            self.frameworks,
            self.databases,
            self.cloud_platforms,
            self.skills,
        ):
            for term in group:
                key = term.lower()
                if key not in seen:
                    seen.add(key)
                    out.append(term)
        return out

    def has_any_signal(self) -> bool:
        """True if any actionable constraint has been captured."""

        return bool(
            self.roles
            or self.all_skill_terms()
            or self.industries
            or self.seniority
            or any(
                (
                    self.wants_personality,
                    self.wants_cognitive,
                    self.wants_technical,
                    self.wants_behavioral,
                    self.wants_leadership,
                    self.wants_communication,
                    self.wants_situational,
                    self.wants_safety,
                    self.wants_simulation,
                )
            )
        )

    def to_dict(self) -> Dict[str, object]:
        from dataclasses import asdict

        return asdict(self)


@dataclass
class ClarificationDecision:
    """Whether — and what — to clarify."""

    needed: bool
    question: Optional[str] = None
    reason: str = ""
    missing: List[str] = field(default_factory=list)


@dataclass
class RefusalDecision:
    """Whether to refuse, and why."""

    should_refuse: bool
    category: Optional[RefusalCategory] = None
    reason: str = ""
    matched: List[str] = field(default_factory=list)


@dataclass
class ComparisonRequest:
    """A structured comparison ask (no generated prose — Phase 6 renders it)."""

    is_comparison: bool
    target_names: List[str] = field(default_factory=list)
    targets: List[dict] = field(default_factory=list)  # resolved catalog documents
    attributes: List[str] = field(default_factory=list)


@dataclass
class RetrievalAspect:
    """One independent retrieval query derived from the constraints."""

    text: str
    kind: str          # e.g. "role", "language", "framework", "assessment_type"
    weight: float = 1.0


@dataclass
class ScoredDoc:
    """A catalogue document with its aggregated retrieval score."""

    document: dict
    score: float
    semantic: float = 0.0
    lexical: float = 0.0
    boost: float = 0.0
    matched_aspects: List[str] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.document["id"]

    @property
    def name(self) -> str:
        return self.document["name"]

    @property
    def url(self) -> str:
        return self.document["url"]


@dataclass
class ConversationState:
    """Everything the analyzer extracts from a stateless message history."""

    messages: List[Message]
    latest_user_message: str
    assistant_questions: List[str]
    user_answers: List[str]
    constraints: Constraints
    previous_recommendations: List[str]  # assessment names seen in prior replies
    refinement_history: List[str]
    turn_count: int


@dataclass
class AgentDecision:
    """The router's structured output for one turn."""

    intent: IntentType
    constraints: Constraints
    recommendations: List[ScoredDoc] = field(default_factory=list)
    aspects: List[RetrievalAspect] = field(default_factory=list)
    clarification: Optional[ClarificationDecision] = None
    refusal: Optional[RefusalDecision] = None
    comparison: Optional[ComparisonRequest] = None
    end_of_conversation: bool = False

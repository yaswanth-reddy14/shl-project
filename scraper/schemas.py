"""Pydantic models for the ingestion pipeline.

Two models, two jobs:

* ``RawAssessment`` mirrors the *provided* catalogue's schema. It is lenient
  (coerces types, tolerates missing optional fields) so a single malformed
  record fails validation loudly instead of corrupting the whole run.
* ``NormalizedAssessment`` is the *clean* shape the API consumes. It is strict:
  every field is present, typed, and already normalized.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RawAssessment(BaseModel):
    """A single record exactly as it appears in the provided catalogue.

    ``extra="ignore"`` drops fields we do not need (e.g. ``scraped_at``,
    ``*_raw`` variants we don't consume) without failing validation.
    """

    model_config = ConfigDict(extra="ignore")

    entity_id: str
    name: str
    link: str
    status: str = "ok"
    remote: str = ""
    adaptive: str = ""
    description: str = ""
    duration: str = ""
    duration_raw: str = ""
    job_levels: List[str] = Field(default_factory=list)
    languages: List[str] = Field(default_factory=list)
    keys: List[str] = Field(default_factory=list)

    @field_validator("entity_id", mode="before")
    @classmethod
    def _coerce_entity_id(cls, value: object) -> str:
        """Accept ints or strings for the id; always store a trimmed string."""

        return str(value).strip()

    @field_validator("name", "link", mode="before")
    @classmethod
    def _require_text(cls, value: object) -> str:
        """Guard the two fields we cannot proceed without."""

        text = "" if value is None else str(value).strip()
        if not text:
            raise ValueError("must be a non-empty string")
        return text


class NormalizedAssessment(BaseModel):
    """The clean, API-ready representation of one assessment."""

    id: str
    name: str
    url: str
    slug: str
    test_type: str  # comma-joined codes, e.g. "P,C" (may be "" if none map)
    test_type_codes: List[str]
    categories: List[str]
    description: str
    duration_minutes: Optional[int]
    duration_label: str
    job_levels: List[str]
    languages: List[str]
    language_count: int
    remote_support: bool
    adaptive: bool

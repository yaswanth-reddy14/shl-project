"""Formatting and guardrail helpers for the LLM layer."""

from __future__ import annotations

import re
from typing import List

from agent.schemas import Constraints
from llm.schemas import GroundedAssessment

_URL_RE = re.compile(r"https?://\S+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def summarize_constraints(constraints: Constraints) -> str:
    """Build a short, deterministic natural-language summary of the need.

    Derived entirely from the structured constraints — no model involved — so
    the conversation summary in the prompt is itself grounded.
    """

    parts: List[str] = []
    if constraints.roles:
        role = constraints.roles[0]
        if constraints.seniority:
            role = f"{constraints.seniority} {role}"
        parts.append(f"Role: {role}")
    elif constraints.seniority:
        parts.append(f"Seniority: {constraints.seniority}")

    skills = constraints.all_skill_terms()
    if skills:
        parts.append("Skills: " + ", ".join(skills[:8]))
    if constraints.industries:
        parts.append("Industry: " + ", ".join(constraints.industries))

    wants = [
        label
        for flag, label in (
            ("wants_personality", "personality"),
            ("wants_cognitive", "cognitive"),
            ("wants_technical", "technical knowledge"),
            ("wants_leadership", "leadership"),
            ("wants_communication", "communication"),
            ("wants_situational", "situational judgement"),
            ("wants_safety", "safety/dependability"),
            ("wants_simulation", "simulation"),
        )
        if getattr(constraints, flag)
    ]
    if wants:
        parts.append("Requested assessment types: " + ", ".join(wants))
    if constraints.spoken_languages:
        parts.append("Languages: " + ", ".join(constraints.spoken_languages))

    return ". ".join(parts) if parts else "No specific constraints captured yet."


def format_assessment_block(assessments: List[GroundedAssessment]) -> str:
    """Render grounded assessments as a compact, numbered evidence block."""

    lines: List[str] = []
    for i, a in enumerate(assessments, start=1):
        langs = ", ".join(a.languages) if a.languages else "n/a"
        lines.append(
            f"[{i}] {a.name}\n"
            f"    test_type: {a.test_type or 'n/a'} | categories: {', '.join(a.categories) or 'n/a'}\n"
            f"    duration: {a.duration_label} | remote: {'yes' if a.remote_support else 'no'} | "
            f"adaptive: {'yes' if a.adaptive else 'no'}\n"
            f"    job_levels: {', '.join(a.job_levels) or 'n/a'}\n"
            f"    languages: {langs}\n"
            f"    description: {a.description or 'n/a'}"
        )
    return "\n".join(lines) if lines else "(no assessments supplied)"


def strip_urls(text: str) -> str:
    """Remove raw URLs and markdown links from prose.

    A guardrail: the structured recommendation list carries the authoritative
    URLs, so any URL Gemini writes in prose is at best redundant and at worst
    hallucinated. We strip them, keeping the link's visible text.
    """

    text = _MD_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub("", text)
    # Tidy up whitespace/punctuation left behind.
    text = re.sub(r"\(\s*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


# Deterministic plain-prose fallback: if cleanup empties the reply (Gemini
# emitted nothing but Markdown scaffolding), we still return a complete sentence.
# The structured `recommendations` array remains the authoritative list.
_SAFE_REPLY = (
    "Based on the role requirements, I found several SHL assessments that match. "
    "Please review the recommendations below."
)

# A final line that is *only* Markdown scaffolding: a bullet / heading / block-
# quote / table marker or an ordered-list marker, optionally trailed by stray
# emphasis or blank lines. Matches "*", "-", "+", "•", "***", "#", "1.", "1)",
# and mixed junk like "* **" — i.e. a marker with no list-item text after it.
_TRAILING_MARKER_LINE_RE = re.compile(
    r"(?:\n|^)[ \t]*(?:[*+\-•>#|]+|\d+[.)])[ \t]*[*_~`#>|\s]*$"
)
# A dangling emphasis run at the very end that was opened but never filled, e.g.
# a reply ending "...consider **" or "...text ~~". Only fires when the run is
# preceded by whitespace (or starts the string), so a *closed* "**bold**" — whose
# trailing markers sit against a word character — is left intact.
_TRAILING_OPENER_RE = re.compile(r"(?:(?<=\s)|^)[*_~`#>|]+[ \t]*$")

# Punctuation that reads as an unfinished sentence once its list is stripped
# (a list-introducing colon, a trailing comma, a dangling dash).
_DANGLING_TERMINATOR_RE = re.compile(r"\s*[:;,\-–—]+\s*$")


def sanitize_reply(text: str) -> str:
    """Full reply guardrail: strip URLs and dangling Markdown; end on a sentence.

    The structured ``recommendations`` array is the authoritative shortlist, so
    the reply must be clean natural language. Any trailing Markdown scaffolding
    Gemini emits — a bullet, an unfilled list marker, an unclosed ``**``/``*``, a
    heading ``#``, an ordered ``1.``, or a list-introducing colon — is removed,
    and the reply is guaranteed to end with a complete sentence rather than a
    dangling marker (falling back to a deterministic sentence if nothing remains).
    """

    cleaned = strip_urls(text or "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Peel trailing Markdown scaffolding until the tail stops changing (handles
    # several stacked markers, e.g. "\n* **\n-").
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = cleaned.rstrip()
        cleaned = _TRAILING_MARKER_LINE_RE.sub("", cleaned).rstrip()
        cleaned = _TRAILING_OPENER_RE.sub("", cleaned).rstrip()

    # Close an unfinished trailing clause (e.g. "...assessments:" -> "...assessments.").
    cleaned = _DANGLING_TERMINATOR_RE.sub(".", cleaned).strip()

    if not cleaned:
        return _SAFE_REPLY
    # Guarantee a sentence terminator when the reply ends on a bare word.
    if cleaned[-1].isalnum():
        cleaned += "."
    return cleaned

"""Regression tests for reply sanitization (`llm.utils.sanitize_reply`).

The structured ``recommendations`` array is the authoritative shortlist, so the
reply string must never leak incomplete Markdown — the exact defect reported in
the field was a reply ending in "...assessments:\n\n* **" (Gemini opening a
Markdown list it never filled). These tests pin that class of bug shut.
"""

from __future__ import annotations

import re

import pytest

from llm.response_builder import ResponseBuilder
from llm.schemas import PromptContext
from llm.utils import _SAFE_REPLY, sanitize_reply
from agent.schemas import AgentDecision, IntentType, Constraints

# A reply may not END with Markdown scaffolding: a bullet / heading / blockquote /
# table / emphasis marker or an ordered-list marker, alone or trailed by junk.
_DANGLING_TAIL = re.compile(r"(?:[*_~`#>|]|(?:\n|^)[ \t]*(?:[-+•]|\d+[.)]))[ \t]*$")


def _has_dangling_markdown(text: str) -> bool:
    return bool(_DANGLING_TAIL.search(text))


# --- the reported defect ----------------------------------------------------

def test_bullet_then_unclosed_bold_is_stripped():
    """The exact field failure: an intro colon + bullet + unclosed bold."""

    raw = (
        "For a Developer role requiring Java, Spring, and AWS skills, consider "
        "these SHL assessments:\n\n* **"
    )
    out = sanitize_reply(raw)
    assert out == (
        "For a Developer role requiring Java, Spring, and AWS skills, consider "
        "these SHL assessments."
    )
    assert not _has_dangling_markdown(out)


# --- every dangling-marker variant the requirements enumerate ---------------

# Realistic dangling tails: Gemini opened Markdown at a line start or after a
# space, then stopped. The leading boundary (space / newline) is what makes it
# "dangling" — a marker glued inside a word (e.g. "C#") is real content, not
# scaffolding, and is covered by the preservation tests below.
_BASE = "The recommended assessments cover the required skills"


@pytest.mark.parametrize(
    "tail",
    [
        ".\n\n*", ".\n\n-", ".\n\n+", ".\n\n•",   # bullets on a fresh line
        " **", " ***", ":\n\n* **", " - **",         # unclosed / mixed emphasis
        "\n\n#", "\n\n##", "\n\n###",                 # headings
        ":\n\n1.", ":\n\n1)", ":\n\n2.", ":\n\n10.",  # ordered-list markers
        " >", " |", " ~~", " `",                       # blockquote / table / other
        ".\n\n*\n-\n+",                                # stacked markers
    ],
)
def test_trailing_markdown_variants_removed(tail):
    out = sanitize_reply(_BASE + tail)
    assert not _has_dangling_markdown(out)
    assert out  # never empties to nothing
    assert out[-1] in ".!?…"  # ends on a complete sentence


# --- sentence-completion guarantee ------------------------------------------

def test_list_introducing_colon_becomes_period():
    assert sanitize_reply("Here are the matching assessments:") == (
        "Here are the matching assessments."
    )


def test_trailing_comma_or_dash_becomes_period():
    assert sanitize_reply("These assessments fit the role,") == "These assessments fit the role."
    assert sanitize_reply("These assessments fit the role -") == "These assessments fit the role."


def test_bare_word_ending_gets_terminator():
    assert sanitize_reply("These assessments fit the role") == "These assessments fit the role."


def test_only_markdown_falls_back_to_safe_sentence():
    for junk in ("* **", "\n\n*", "###", "1.", "   -   "):
        assert sanitize_reply(junk) == _SAFE_REPLY
    assert sanitize_reply("") == _SAFE_REPLY
    assert not _has_dangling_markdown(_SAFE_REPLY)


# --- legitimate content is preserved (no over-stripping) --------------------

def test_clean_reply_is_unchanged():
    reply = (
        "Based on the role requirements, I found several SHL assessments that "
        "match the required Java, Spring, and AWS skills. Please review the "
        "recommendations below."
    )
    assert sanitize_reply(reply) == reply


def test_question_and_exclamation_endings_preserved():
    assert sanitize_reply("Which seniority level are you hiring for?") == (
        "Which seniority level are you hiring for?"
    )
    assert sanitize_reply("Great, happy to help!") == "Great, happy to help!"


def test_closed_bold_with_content_is_preserved():
    """A *closed* emphasis pair sits against a word char and must survive."""

    out = sanitize_reply("This role needs strong **Java** skills.")
    assert "**Java**" in out


def test_real_list_item_with_text_is_not_truncated():
    """Only *empty* trailing markers are stripped; a marker with item text stays."""

    out = sanitize_reply("Options:\n- Java Frameworks assessment")
    assert "Java Frameworks assessment" in out


def test_midsentence_number_and_punctuation_preserved():
    assert sanitize_reply("You should assess all 3 candidates.") == (
        "You should assess all 3 candidates."
    )


def test_hash_glued_to_word_preserved():
    """A '#' fused to a word is a domain token (C#), not a heading marker."""

    assert sanitize_reply("This role requires C# proficiency.") == (
        "This role requires C# proficiency."
    )
    assert "C#" in sanitize_reply("Candidates should be strong in C#")


# --- integration through ResponseBuilder.build() ----------------------------

def test_build_sanitizes_gemini_output():
    """The builder is the only place reply text is mutated; verify end-to-end."""

    decision = AgentDecision(intent=IntentType.RECOMMENDATION, constraints=Constraints())
    context = PromptContext(intent="recommendation", conversation_summary="Role: Developer")
    result = ResponseBuilder().build(
        decision, context, "Here are the assessments that match your needs:\n\n* **"
    )
    assert not _has_dangling_markdown(result.reply)
    assert result.reply.endswith(".")

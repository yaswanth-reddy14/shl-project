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
from llm.schemas import GroundedAssessment, PromptContext
from llm.utils import _COMPLETION_SENTENCE, _SAFE_REPLY, finalize_reply, sanitize_reply
from agent.schemas import AgentDecision, IntentType, Constraints


def _context_with_recommendation(summary: str = "Role: Developer") -> PromptContext:
    """A recommendation context carrying one grounded assessment (non-empty recs)."""

    doc = {
        "id": "x1",
        "name": "Core Java (Advanced Level) (New)",
        "url": "https://www.shl.com/products/product-catalog/view/core-java-advanced-level-new/",
        "metadata": {"test_type": "K"},
    }
    ctx = PromptContext(intent="recommendation", conversation_summary=summary)
    ctx.grounded_assessments = [GroundedAssessment.from_document(doc)]
    return ctx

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


# --- incomplete final-sentence completion (finalize_reply) ------------------

def test_reported_incomplete_final_sentence_replaced():
    """The exact field failure: a complete sentence followed by a fragment."""

    raw = (
        "The recommended SHL assessments collectively evaluate a developer's "
        "knowledge across essential programming languages and frameworks. These options."
    )
    assert finalize_reply(raw) == (
        "The recommended SHL assessments collectively evaluate a developer's "
        "knowledge across essential programming languages and frameworks. "
        "Please review the recommendations below."
    )


@pytest.mark.parametrize(
    "fragment",
    [
        "These options.", "The following.", "This provides.", "The above.",
        "These assessments.", "The comprehensive assessment.", "It.", "They.",
        "This includes.", "The following options.",
    ],
)
def test_incomplete_fragment_endings_replaced(fragment):
    head = "These SHL assessments match the required skills."
    out = finalize_reply(f"{head} {fragment}")
    assert out == f"{head} {_COMPLETION_SENTENCE}"
    assert fragment not in out.replace(_COMPLETION_SENTENCE, "")


@pytest.mark.parametrize(
    "conjunction",
    ["and", "or", "but", "with", "for", "to", "of", "as well as", "including", "such as"],
)
def test_trailing_conjunction_endings_replaced(conjunction):
    out = finalize_reply(f"These assessments evaluate core skills {conjunction}")
    assert out.endswith(_COMPLETION_SENTENCE)


def test_single_incomplete_sentence_becomes_completion():
    assert finalize_reply("These options.") == _COMPLETION_SENTENCE
    assert finalize_reply("This provides.") == _COMPLETION_SENTENCE
    assert finalize_reply("These assessments evaluate skills and") == _COMPLETION_SENTENCE


def test_complete_reply_unchanged_by_finalize():
    good = (
        "These SHL assessments match the required Java and Spring skills. "
        "Please review the recommendations below."
    )
    assert finalize_reply(good) == good


@pytest.mark.parametrize(
    "sentence",
    [
        "This works well.",
        "They differ in focus.",
        "It helps hiring teams.",
        "These assessments cover Java.",
        "This assessment evaluates coding ability.",
    ],
)
def test_complete_short_sentences_not_flagged(sentence):
    out = finalize_reply(f"Here is context about the role. {sentence}")
    assert out.endswith(sentence)
    assert _COMPLETION_SENTENCE not in out


def test_finalize_without_completion_drops_fragment():
    """Non-shortlist intents drop the fragment without adding the pointer."""

    assert finalize_reply("First complete sentence. These options.", completion=None) == (
        "First complete sentence."
    )


def test_finalize_is_idempotent():
    once = finalize_reply("Some intro about the role. These options.")
    assert finalize_reply(once) == once


# --- clarification questions must never be altered --------------------------

def test_finalize_preserves_two_sentence_clarification_question():
    """Regression: a question ending in a preposition must not be dropped."""

    q = "Happy to help. Which role or purpose is this assessment for?"
    assert finalize_reply(q) == q
    assert finalize_reply(q, completion=None) == q


@pytest.mark.parametrize(
    "question",
    [
        "Which role or purpose is this assessment for?",
        "What seniority level are you hiring for?",
        "Would you like to include a personality or cognitive assessment, or keep it skills-only?",
        "Got it. What seniority level are you hiring for (e.g. graduate, mid-level, senior)?",
    ],
)
def test_finalize_never_alters_questions(question):
    assert finalize_reply(question) == question
    assert finalize_reply(question, completion=None) == question


def test_build_preserves_clarification_question():
    """End-to-end: a clarification turn keeps its full question."""

    q = "Happy to help. Which role or purpose is this assessment for?"
    decision = AgentDecision(intent=IntentType.CLARIFICATION, constraints=Constraints())
    context = PromptContext(intent="clarification", conversation_summary="", clarification_question=q)
    result = ResponseBuilder().build(decision, context, q)
    assert result.reply == q


def test_build_completes_incomplete_final_sentence():
    """End-to-end: a shortlist turn closes a truncated sentence with the pointer."""

    decision = AgentDecision(intent=IntentType.RECOMMENDATION, constraints=Constraints())
    context = _context_with_recommendation()
    llm_text = (
        "The recommended SHL assessments collectively evaluate a developer's "
        "knowledge across essential programming languages and frameworks. These options."
    )
    result = ResponseBuilder().build(decision, context, llm_text)
    assert result.reply.endswith("Please review the recommendations below.")
    assert "These options." not in result.reply


# --- reported dangling subordinate-clause fragment --------------------------

def test_reported_subordinate_clause_fragment_replaced():
    """The exact field failure: a trailing 'While ...' subordinate-clause fragment."""

    raw = (
        "The available assessments can help evaluate conceptual knowledge and "
        "practical application of machine learning, alongside Python programming "
        "skills. While the technical skills."
    )
    assert finalize_reply(raw) == (
        "The available assessments can help evaluate conceptual knowledge and "
        "practical application of machine learning, alongside Python programming "
        "skills. Please review the recommendations below."
    )


@pytest.mark.parametrize(
    "fragment",
    [
        "While the technical skills.",
        "Although the required competencies.",
        "Because the core knowledge.",
        "Whereas the practical application.",
    ],
)
def test_subordinate_clause_fragments_detected(fragment):
    head = "These SHL assessments match the required skills."
    out = finalize_reply(f"{head} {fragment}")
    assert out == f"{head} {_COMPLETION_SENTENCE}"


@pytest.mark.parametrize(
    "sentence",
    [
        "While useful, these assessments also measure aptitude.",
        "Although concise, they cover the core skills.",
        "While the tests are technical, they remain accessible.",
    ],
)
def test_complete_subordinate_sentences_not_flagged(sentence):
    out = finalize_reply(f"Here is context about the role. {sentence}")
    assert out.endswith(sentence)
    assert _COMPLETION_SENTENCE not in out


def test_grammatically_complete_sentence_left_unchanged():
    """A complete (if terse) final sentence must never be altered — no false positive."""

    text = (
        "The recommended SHL assessments address the core technical competencies "
        "required for a Developer role, specifically covering knowledge of Java."
    )
    assert finalize_reply(text) == text


# --- append is keyed on recommendation presence (requirement 6) -------------

def test_build_appends_pointer_only_when_recommendations_present():
    decision = AgentDecision(intent=IntentType.RECOMMENDATION, constraints=Constraints())
    llm_text = "These assessments cover the role. While the technical skills."

    with_recs = ResponseBuilder().build(decision, _context_with_recommendation(), llm_text)
    assert with_recs.reply == "These assessments cover the role. Please review the recommendations below."

    # Recommendation intent but no grounded assessments -> no recs -> reply untouched.
    empty_ctx = PromptContext(intent="recommendation", conversation_summary="Role: Developer")
    without_recs = ResponseBuilder().build(decision, empty_ctx, llm_text)
    assert without_recs.recommendations == []
    assert without_recs.reply == llm_text  # left exactly as produced


def test_build_never_modifies_clarification_or_refusal_replies():
    """Clarification and refusal replies are left verbatim (comparison is finalized
    separately — see tests/test_offtopic_and_finalize.py)."""

    llm_text = "These assessments cover the role. While the technical skills."
    for intent in (IntentType.CLARIFICATION, IntentType.REFUSAL):
        decision = AgentDecision(intent=intent, constraints=Constraints())
        context = PromptContext(intent=intent.value, conversation_summary="")
        result = ResponseBuilder().build(decision, context, llm_text)
        assert result.recommendations == []
        assert result.reply == llm_text  # verbatim, even with a trailing fragment

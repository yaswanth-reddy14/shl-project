"""Formatting and guardrail helpers for the LLM layer."""

from __future__ import annotations

import re
from typing import List, Optional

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


# --- final-sentence completion ---------------------------------------------
# `sanitize_reply` removes *formatting* junk; the model can still stop mid-thought
# and emit a grammatically-terminated but semantically incomplete final sentence
# (e.g. "...and frameworks. These options."). This layer detects such a fragment
# and replaces it with a deterministic closing sentence, keeping earlier content.

# The deterministic completion used when the final sentence is incomplete.
_COMPLETION_SENTENCE = "Please review the recommendations below."

# Words that leave a sentence dangling if they are the last word: conjunctions,
# prepositions, and articles. Demonstratives ("this"/"that") are excluded here
# ("...need this." is complete) and handled as bare-fragment sentences instead.
_TRAILING_INCOMPLETE_WORDS = frozenset({
    # conjunctions
    "and", "or", "but", "nor", "yet", "so", "because", "although", "though",
    "while", "whereas", "plus", "either", "neither",
    # prepositions
    "with", "for", "to", "of", "in", "on", "at", "by", "from", "as", "into",
    "onto", "about", "over", "under", "between", "across", "through", "per",
    "without", "within", "upon", "toward", "towards", "regarding", "concerning",
    # articles / connectors
    "the", "a", "an", "including", "such", "via",
})

# Transitive verbs that demand an object; dangling as the final word => truncated
# (e.g. "This provides.").
_DANGLING_TRANSITIVE_VERBS = frozenset({
    "provide", "provides", "include", "includes", "offer", "offers",
    "ensure", "ensures", "evaluate", "evaluates", "cover", "covers",
    "deliver", "delivers", "enable", "enables", "encompass", "encompasses",
    "comprise", "comprises", "assess", "assesses", "measure", "measures",
    "address", "addresses", "combine", "combines", "involve", "involves",
    "require", "requires", "feature", "features", "support", "supports",
    "target", "targets", "reflect", "reflects", "demonstrate", "demonstrates",
    "indicate", "indicates", "highlight", "highlights", "represent", "represents",
    "present", "presents", "enhance", "enhances", "facilitate", "facilitates",
})

# Whole-sentence fragments: a subject/determiner with no predicate.
_FRAGMENT_SENTENCE_RE = re.compile(
    r"^(?:the following|the above|the below|as follows|the aforementioned|"
    r"these options|those options|the options|these assessments|those assessments|"
    r"the assessments|the recommendations|the results|the choices|the tools|"
    r"the solutions|these|those|this|it|they)\s*[.!?…]*$",
    re.IGNORECASE,
)

# Participles that are almost always adjectival (not the sentence's verb), so
# they must not count as a predicate — "The following options." is a fragment.
_ADJECTIVAL_PARTICIPLES = frozenset({
    "following", "aforementioned", "given", "related", "required", "preferred",
    "recommended", "listed", "mentioned", "corresponding", "leading",
    "outstanding", "existing", "remaining", "underlying",
})

# Subjects that commonly begin a truncated noun phrase.
_DETERMINER_STARTS = frozenset({
    "the", "a", "an", "this", "that", "these", "those", "it", "they",
    "he", "she", "we", "you", "i",
})

# Subordinating conjunctions (a small closed grammatical class). A complete
# complex sentence they introduce joins a main clause with a comma
# ("While useful, they help."); a final sentence that opens with one and has no
# comma is a dangling subordinate-clause fragment ("While the technical skills.").
# Deliberately excludes polysemous words (as/since/before/after/if/when) that
# commonly begin complete sentences, to avoid false positives.
_SUBORDINATE_OPENERS = frozenset({
    "although", "though", "while", "whereas", "because", "unless",
    "until", "whenever", "wherever",
})

# Verbs / auxiliaries recognised when checking that a short sentence has a
# predicate (kept broad so genuine short sentences are not misread as fragments).
_VERB_LEXICON = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "am",
    "has", "have", "had", "do", "does", "did",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must",
    "make", "makes", "give", "gives", "get", "gets", "take", "takes",
    "use", "uses", "show", "shows", "find", "finds", "see", "sees",
    "consider", "considers", "review", "reviews", "recommend", "recommends",
    "help", "helps", "work", "works", "differ", "differs", "vary", "varies",
    "range", "ranges", "focus", "focuses", "fit", "fits", "suit", "suits",
    "match", "matches", "test", "tests", "examine", "examines", "check", "checks",
    "verify", "verifies", "screen", "screens", "map", "maps", "gauge", "gauges",
    "assess", "assesses", "measure", "measures", "evaluate", "evaluates",
    "cover", "covers", "include", "includes", "provide", "provides",
    "offer", "offers", "support", "supports", "target", "targets",
    "ensure", "ensures", "require", "requires", "combine", "combines",
    "address", "addresses", "reflect", "reflects", "enable", "enables",
})


def _split_sentences(text: str) -> List[str]:
    """Split prose into sentences on terminal punctuation followed by whitespace."""

    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _sentence_words(sentence: str) -> List[str]:
    """Alphabetic word tokens (keeps intra-word apostrophes/hyphens)."""

    return re.findall(r"[A-Za-z][A-Za-z'’-]*", sentence)


def _has_predicate(words: List[str]) -> bool:
    """Heuristic: does the sentence contain a verb (lexicon or -ing/-ed form)?"""

    for word in words:
        lw = word.lower()
        if lw in _VERB_LEXICON:
            return True
        if lw in _ADJECTIVAL_PARTICIPLES:
            continue
        if len(lw) > 4 and (lw.endswith("ing") or lw.endswith("ed")):
            return True
    return False


def _is_incomplete_sentence(sentence: str) -> bool:
    """True if the sentence is grammatically incomplete / a truncated fragment."""

    s = sentence.strip()
    if not s:
        return True
    # A question or exclamation is complete by construction — never treat it as a
    # fragment. This preserves clarification questions, which legitimately end in
    # a preposition ("...what is this assessment for?").
    if s.endswith("?") or s.endswith("!"):
        return False
    if _FRAGMENT_SENTENCE_RE.match(s):
        return True

    words = _sentence_words(s)
    if not words:
        return True

    last = words[-1].lower()
    if last in _TRAILING_INCOMPLETE_WORDS:
        return True
    if last in _DANGLING_TRANSITIVE_VERBS:
        return True

    # Short noun-phrase fragment: a determiner-led clause of <=4 words, no verb.
    if len(words) <= 4 and words[0].lower() in _DETERMINER_STARTS and not _has_predicate(words):
        return True

    # Dangling subordinate clause: opens with a subordinating conjunction but
    # never joins a main clause (no comma), e.g. "While the technical skills."
    if words[0].lower() in _SUBORDINATE_OPENERS and "," not in s:
        return True
    return False


def finalize_reply(text: str, *, completion: Optional[str] = _COMPLETION_SENTENCE) -> str:
    """Guarantee the reply ends on a complete sentence.

    If the final sentence is detectably incomplete — a trailing conjunction /
    preposition / article, a dangling transitive verb, or a bare noun-phrase
    fragment such as "These options." / "The following." — it is dropped. When a
    ``completion`` is supplied it is appended as the closing sentence (the
    low-confidence path); otherwise the fragment is simply removed. All earlier
    sentences are preserved unchanged.
    """

    text = (text or "").strip()
    if not text:
        return completion or text

    sentences = _split_sentences(text)
    if not sentences or not _is_incomplete_sentence(sentences[-1]):
        return text

    head = " ".join(sentences[:-1]).strip()
    if head and head[-1] not in ".!?…":
        head += "."
    if completion:
        return f"{head} {completion}".strip() if head else completion
    return head if head else text

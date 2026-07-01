"""Shared, side-effect-free text helpers for the reasoning layer.

Centralizing tokenization and vocabulary matching here keeps every engine
consistent and avoids re-implementing the same string logic in each module.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace."""

    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def tokenize(text: str) -> List[str]:
    """Lowercase word/tech-token list (keeps ``c++``, ``c#``, ``.net``)."""

    return _TOKEN_RE.findall((text or "").lower())


def token_set(text: str) -> set[str]:
    return set(tokenize(text))


def _term_matches(term: str, text: str) -> bool:
    """Grounded term match: word boundaries for plain words, substring else.

    Plain alphanumeric single words use word boundaries (so ``go`` does not fire
    inside ``google``); multi-word or symbol-bearing terms match as substrings.
    """

    term = term.lower()
    if re.fullmatch(r"[a-z0-9]+", term) and len(term) >= 2:
        return re.search(rf"\b{re.escape(term)}\b", text) is not None
    return term in text


def find_terms(text: str, vocabulary: Iterable[str]) -> List[str]:
    """Return vocabulary entries present in ``text``, order-preserved & unique."""

    lowered = normalize(text)
    found: List[str] = []
    seen: set[str] = set()
    for term in vocabulary:
        if term.lower() in seen:
            continue
        if _term_matches(term, lowered):
            seen.add(term.lower())
            found.append(term)
    return found


def find_mapped(text: str, mapping: Dict[str, str]) -> List[str]:
    """Match keys of ``mapping`` in text; return the canonical mapped values."""

    lowered = normalize(text)
    out: List[str] = []
    seen: set[str] = set()
    for trigger, canonical in mapping.items():
        if canonical.lower() in seen:
            continue
        if _term_matches(trigger, lowered):
            seen.add(canonical.lower())
            out.append(canonical)
    return out


def unique_preserve(items: Iterable[str]) -> List[str]:
    """De-duplicate case-insensitively while preserving first-seen order."""

    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        key = item.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out


def contains_any(text: str, phrases: Iterable[str]) -> Tuple[bool, List[str]]:
    """Return ``(matched?, matched_phrases)`` for a set of literal phrases."""

    lowered = normalize(text)
    hits = [p for p in phrases if p.lower() in lowered]
    return (bool(hits), hits)

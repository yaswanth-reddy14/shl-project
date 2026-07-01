"""Comparison request detection and target resolution.

Detects "what's the difference between X and Y" style turns and resolves the
named assessments against the catalogue (by name / alias / abbreviation). It
returns a *structured* :class:`ComparisonRequest` — it does not write any
comparison prose (that is Phase 6, grounded on these resolved documents).
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

from agent.schemas import ComparisonRequest
from agent.utils import normalize, token_set

logger = logging.getLogger(__name__)

_COMPARE_TRIGGER = re.compile(
    r"\b(difference|differ|compare|comparison|versus|vs\.?)\b", re.IGNORECASE
)

# Attributes worth surfacing in a grounded comparison.
_DEFAULT_ATTRIBUTES = [
    "test_type", "categories", "duration_label", "job_levels", "languages",
    "remote_support", "adaptive",
]

# Common abbreviations users type instead of full catalogue names.
_ABBREVIATIONS = {
    "opq": "occupational personality questionnaire",
    "opq32r": "occupational personality questionnaire opq32r",
    "dsi": "dependability and safety instrument",
    "gsa": "global skills assessment",
    "mq": "motivation questionnaire",
    "g+": "verify interactive g+",
    "verify g+": "verify interactive g+",
}


class ComparisonEngine:
    """Detects comparisons and resolves their targets to catalogue documents."""

    def __init__(self, documents: List[dict]) -> None:
        # Index documents by lowercased name and by alias for fast resolution.
        self._by_name: Dict[str, dict] = {}
        self._name_tokens: List[tuple[str, set, dict]] = []
        for doc in documents:
            name_l = doc["name"].lower()
            self._by_name[name_l] = doc
            self._name_tokens.append((name_l, token_set(doc["name"]), doc))

    def resolve_name(self, name: str) -> Optional[str]:
        """Public helper: resolve a user-typed name to a catalogue product name."""

        doc = self._resolve(name)
        return doc["name"] if doc else None

    @property
    def abbreviations(self) -> Dict[str, str]:
        return _ABBREVIATIONS

    def detect(self, message: str) -> ComparisonRequest:
        """Return a structured comparison request for ``message``."""

        if not _COMPARE_TRIGGER.search(message or ""):
            return ComparisonRequest(is_comparison=False)

        target_names = self._extract_candidate_names(message)
        targets = [doc for doc in (self._resolve(name) for name in target_names) if doc]

        # De-duplicate resolved targets by id, preserving order.
        seen: set[str] = set()
        unique_targets: List[dict] = []
        for doc in targets:
            if doc["id"] not in seen:
                seen.add(doc["id"])
                unique_targets.append(doc)

        return ComparisonRequest(
            is_comparison=True,
            target_names=target_names,
            targets=unique_targets,
            attributes=_DEFAULT_ATTRIBUTES,
        )

    # -- resolution -----------------------------------------------------------

    def _extract_candidate_names(self, message: str) -> List[str]:
        """Split the comparison clause into candidate assessment names."""

        text = message.strip().rstrip("?.")
        # Focus on the clause after the trigger word ("...difference between A and B").
        match = re.search(r"(?:difference|compare|comparison|versus|vs\.?)\s+(.*)", text, re.IGNORECASE)
        clause = match.group(1) if match else text
        # Strip a leading connector ("between", "of", "the") left by the trigger.
        clause = re.sub(r"^\s*(between|of|the|among)\s+", "", clause, flags=re.IGNORECASE)
        # Split on connectors used between the two items.
        parts = re.split(r"\s+(?:and|or|vs\.?|versus|,|&)\s+", clause, flags=re.IGNORECASE)
        return [p.strip() for p in parts if p.strip()]

    def _resolve(self, name: str) -> Optional[dict]:
        """Resolve a user-typed name to a catalogue document (best effort)."""

        key = normalize(name)
        key = re.sub(r"^(the|a|an)\s+", "", key)  # strip leading article
        # Expand a known abbreviation, whether the whole string or a single token.
        if key in _ABBREVIATIONS:
            key = _ABBREVIATIONS[key]
        else:
            for token in key.split():
                if token in _ABBREVIATIONS:
                    key = _ABBREVIATIONS[token]
                    break

        # 1. Exact / substring name match.
        if key in self._by_name:
            return self._by_name[key]
        for name_l, doc in self._by_name.items():
            if key and (key in name_l or name_l in key):
                return doc

        # 2. Token-overlap fallback (highest Jaccard wins, with a floor).
        query_tokens = token_set(key)
        if not query_tokens:
            return None
        best, best_score = None, 0.0
        for name_l, name_tokens, doc in self._name_tokens:
            if not name_tokens:
                continue
            overlap = len(query_tokens & name_tokens) / len(query_tokens | name_tokens)
            if overlap > best_score:
                best, best_score = doc, overlap
        return best if best_score >= 0.34 else None

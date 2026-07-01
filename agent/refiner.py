"""Refinement engine.

Interprets mid-conversation edits ("actually add personality tests", "drop
REST") as *deltas* on the accumulated constraints, never a restart. It sets
assessment-type flags, adds/removes skill entities, and records forced
include/exclude directives that the planner and reranker honour.
"""

from __future__ import annotations

import logging
import re
from typing import Callable, List, Optional

from agent.constraints import ConstraintExtractor, _TYPE_FLAGS
from agent.schemas import Constraints
from agent.utils import normalize

logger = logging.getLogger(__name__)

_ADD_RE = re.compile(r"\b(add|include|append|also want|also need|plus)\b(.*)", re.IGNORECASE)
_REMOVE_RE = re.compile(
    r"\b(remove|drop|delete|exclude|take out|get rid of|without|no)\b(.*)", re.IGNORECASE
)
_REPLACE_RE = re.compile(r"\b(replace|swap|switch)\b(.*?)\bwith\b(.*)", re.IGNORECASE)

# Bound an edit's target to its own clause so "drop X. final list: Y and Z" does
# not accidentally treat the kept items (Y, Z) as part of the removal.
_CLIP_RE = re.compile(r"[.;\n]|\bfinal\b|\bkeep\b|\bonly\b|\binstead\b|\bkeeping\b", re.IGNORECASE)


class RefinementEngine:
    """Applies a refinement turn to the running constraints."""

    def __init__(
        self,
        extractor: ConstraintExtractor | None = None,
        name_resolver: Optional[Callable[[str], Optional[str]]] = None,
    ) -> None:
        self._extractor = extractor or ConstraintExtractor()
        # Resolves a user-typed product name/abbreviation to a catalogue name so
        # "drop the OPQ" can exclude a specific instrument, not just a skill.
        self._resolve_name = name_resolver

    def apply(self, constraints: Constraints, message: str) -> Constraints:
        """Return the constraints updated by the refinement in ``message``.

        Mutates and returns ``constraints`` so accumulated context is preserved
        (the API is stateless, but within a single turn's rebuild we thread the
        same object). Handles replace, then remove, then add.
        """

        text = normalize(message)

        replace = _REPLACE_RE.search(text)
        if replace:
            self._remove(constraints, replace.group(2))
            self._add(constraints, replace.group(3))
            return constraints

        remove = _REMOVE_RE.search(text)
        if remove:
            self._remove(constraints, self._clip(remove.group(2)))

        add = _ADD_RE.search(text)
        if add:
            self._add(constraints, add.group(2))
        else:
            # Even without an explicit "add", fold in any new entities/type asks.
            self._add(constraints, text)

        return constraints

    # -- helpers --------------------------------------------------------------

    def _add(self, constraints: Constraints, fragment: str) -> None:
        """Merge new entities and set any assessment-type flags in ``fragment``."""

        from agent.constraints import merge_constraints

        merge_constraints(constraints, self._extractor.extract(fragment))
        for term in self._entities(fragment):
            if term not in constraints.forced_include:
                constraints.forced_include.append(term)

    def _remove(self, constraints: Constraints, fragment: str) -> None:
        """Drop entities named in ``fragment`` and clear their type flags."""

        lowered = normalize(fragment)

        # Clear assessment-type flags mentioned in the removal.
        for trigger, flag in _TYPE_FLAGS.items():
            if trigger in lowered:
                setattr(constraints, flag, False)

        # Remove matching skill entities from every list.
        for attr in (
            "skills", "programming_languages", "frameworks", "databases",
            "cloud_platforms", "industries",
        ):
            values = getattr(constraints, attr)
            setattr(constraints, attr, [v for v in values if v.lower() not in lowered])

        for term in self._entities(fragment):
            if term not in constraints.forced_exclude:
                constraints.forced_exclude.append(term)

        # Named-product removal ("drop the OPQ"): resolve to a catalogue name so
        # the planner can exclude that specific instrument by name.
        if self._resolve_name:
            resolved = self._resolve_name(fragment)
            if resolved and resolved not in constraints.forced_exclude:
                constraints.forced_exclude.append(resolved)

    def _clip(self, fragment: str) -> str:
        """Return only the edit's own clause (up to a sentence/keyword boundary)."""

        return _CLIP_RE.split(fragment, maxsplit=1)[0].strip()

    def _entities(self, fragment: str) -> List[str]:
        """All concrete entities the extractor recognizes in a fragment."""

        extracted = self._extractor.extract(fragment)
        return extracted.all_skill_terms() + extracted.industries + extracted.roles

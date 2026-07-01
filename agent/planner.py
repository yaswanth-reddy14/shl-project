"""Multi-aspect query planner + hybrid retrieval execution.

The single biggest lever on Recall@10. Instead of embedding one giant query,
we decompose the constraints into independent *aspects* (one per skill, tool,
role, industry, and requested assessment type), retrieve each aspect on its own,
and merge. This surfaces the full breadth of a multi-skill shortlist that a
single query vector collapses.

Retrieval per aspect is **hybrid**: semantic (FAISS) + lexical (BM25), combined
on a normalized scale. Aggregation rewards documents that match *multiple*
aspects (coverage) and applies deterministic metadata boosts. No LLM.

Dependencies (semantic ``Retriever`` and ``BM25Index``) are injected, so the
planner is reusable and testable and the existing modules are untouched.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Dict, List, Tuple

from agent.constraints import PROGRAMMING_LANGUAGES
from agent.schemas import Constraints, RetrievalAspect, ScoredDoc
from agent.utils import find_mapped, token_set, unique_preserve
from vectorstore.bm25 import BM25Index
from vectorstore.retriever import Retriever

logger = logging.getLogger(__name__)


class RetrievalMode(str, Enum):
    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


# Hybrid blend weights (semantic favoured; lexical sharpens exact-term hits).
_W_SEMANTIC = 0.6
_W_LEXICAL = 0.4

_PER_ASPECT_K = 6
_ASPECT_CAP = 12

# Assessment-type asks -> (aspect query text, boosted test-type code).
_TYPE_ASPECTS: List[Tuple[str, str, str]] = [
    ("wants_personality", "personality and workplace behaviour assessment", "P"),
    ("wants_cognitive", "cognitive ability reasoning aptitude test", "A"),
    ("wants_communication", "communication skills assessment", "K"),
    ("wants_leadership", "leadership potential assessment", "P"),
    ("wants_situational", "situational judgement work scenarios", "B"),
    ("wants_safety", "safety dependability reliability assessment", "P"),
    ("wants_simulation", "job simulation practical exercise", "S"),
    ("wants_technical", "technical knowledge skills test", "K"),
]

# For a real role hire, SHL practice pairs role skills with a personality (and
# often cognitive) measure. Adding these low-weight default aspects mirrors that
# and lifts recall on the OPQ32r / Verify G+ items expected in most shortlists.
_DEFAULT_ASPECTS = [
    RetrievalAspect("occupational personality questionnaire workplace behaviour", "default_personality", 0.7),
    RetrievalAspect("general cognitive ability reasoning test", "default_cognitive", 0.5),
]

_SENIORITY_TO_JOBLEVELS: Dict[str, List[str]] = {
    "Intern": ["Entry-Level", "Graduate"],
    "Entry-level": ["Entry-Level", "Graduate"],
    "Graduate": ["Graduate", "Entry-Level"],
    "Junior": ["Entry-Level", "Graduate"],
    "Mid-level": ["Mid-Professional", "Professional Individual Contributor"],
    "Senior": ["Mid-Professional", "Professional Individual Contributor", "Manager"],
    "Lead": ["Manager", "Front Line Manager"],
    "Principal": ["Mid-Professional", "Professional Individual Contributor"],
    "Staff": ["Mid-Professional", "Professional Individual Contributor"],
    "Manager": ["Manager", "Front Line Manager", "Supervisor"],
    "Supervisor": ["Supervisor", "Front Line Manager"],
    "Director": ["Director", "Executive"],
    "Executive": ["Executive", "Director"],
}

# Deterministic rerank weights.
_B_LEXICAL = 0.02
_B_TYPE_STRONG = 0.05
_B_TYPE_WEAK = 0.03
_B_JOBLEVEL = 0.03
_B_COVERAGE = 0.03
_B_CAP = 0.35

# Penalty for a language-specific assessment whose language the query did not
# ask for. Semantic search conflates lexically-close languages (Java vs.
# JavaScript), so an aspect query of "Java" pulls in "JavaScript (New)" as a
# near-neighbour. This deterministic guard demotes such false friends: if the
# query names one or more programming languages, a document that is *about a
# different, unrequested language* is pushed well below the shortlist. It is
# generic (any language pair), grounded (the language is read from the
# catalogue document's own name), and inert when no language was requested or
# when the document isn't language-specific.
_P_LANG_MISMATCH = 0.5


class MultiAspectPlanner:
    """Plans aspects and executes hybrid multi-aspect retrieval."""

    def __init__(self, retriever: Retriever, bm25: BM25Index, documents: List[dict]) -> None:
        self._retriever = retriever
        self._bm25 = bm25
        self._documents = documents  # aligned to bm25 indices

    # -- aspect planning ------------------------------------------------------

    def plan(self, constraints: Constraints, include_defaults: bool = True) -> List[RetrievalAspect]:
        """Decompose constraints into independent retrieval aspects."""

        aspects: List[RetrievalAspect] = []

        for lang in constraints.programming_languages:
            aspects.append(RetrievalAspect(lang, "language"))
        for fw in constraints.frameworks:
            aspects.append(RetrievalAspect(fw, "framework"))
        for db in constraints.databases:
            aspects.append(RetrievalAspect(db, "database"))
        for cloud in constraints.cloud_platforms:
            aspects.append(RetrievalAspect(cloud, "cloud"))
        for skill in constraints.skills:
            aspects.append(RetrievalAspect(skill, "skill"))
        for industry in constraints.industries:
            aspects.append(RetrievalAspect(industry, "industry"))

        # Role aspect, contextualized by seniority when known.
        for role in constraints.roles:
            text = f"{constraints.seniority} {role}".strip() if constraints.seniority else role
            aspects.append(RetrievalAspect(text, "role", 0.8))

        # Explicit assessment-type asks.
        for flag, text, _code in _TYPE_ASPECTS:
            if getattr(constraints, flag):
                aspects.append(RetrievalAspect(text, "assessment_type"))

        # Refinement forced-includes as extra aspects.
        for term in constraints.forced_include:
            aspects.append(RetrievalAspect(term, "forced_include"))

        # Defaults for a genuine role/skill hire (unless nothing to anchor on).
        if include_defaults and (constraints.roles or constraints.all_skill_terms()):
            aspects.extend(_DEFAULT_ASPECTS)

        return self._dedupe_aspects(aspects)[:_ASPECT_CAP]

    @staticmethod
    def _dedupe_aspects(aspects: List[RetrievalAspect]) -> List[RetrievalAspect]:
        seen: set[str] = set()
        out: List[RetrievalAspect] = []
        for aspect in aspects:
            key = aspect.text.lower().strip()
            if key and key not in seen:
                seen.add(key)
                out.append(aspect)
        return out

    # -- single-aspect hybrid search -----------------------------------------

    def hybrid_search(
        self, query: str, mode: RetrievalMode, k: int = _PER_ASPECT_K
    ) -> List[Tuple[dict, float]]:
        """Retrieve one query under the chosen mode; scores normalized to [0,1]."""

        if mode is RetrievalMode.SEMANTIC:
            return self._minmax(self._semantic(query, k))
        if mode is RetrievalMode.KEYWORD:
            return self._keyword(query, k)  # already normalized in BM25Index

        semantic = {doc["id"]: (doc, s) for doc, s in self._minmax(self._semantic(query, k))}
        lexical = {doc["id"]: (doc, s) for doc, s in self._keyword(query, k)}

        merged: Dict[str, Tuple[dict, float]] = {}
        for doc_id in set(semantic) | set(lexical):
            doc = (semantic.get(doc_id) or lexical.get(doc_id))[0]
            score = _W_SEMANTIC * (semantic.get(doc_id, (None, 0.0))[1]) + _W_LEXICAL * (
                lexical.get(doc_id, (None, 0.0))[1]
            )
            merged[doc_id] = (doc, score)
        ranked = sorted(merged.values(), key=lambda pair: pair[1], reverse=True)
        return ranked[:k]

    def _semantic(self, query: str, k: int) -> List[Tuple[dict, float]]:
        return [(r.document, r.semantic_score) for r in self._retriever.search(query, top_k=k)]

    def _keyword(self, query: str, k: int) -> List[Tuple[dict, float]]:
        return [(self._documents[i], s) for i, s in self._bm25.search(query, top_k=k)]

    @staticmethod
    def _minmax(pairs: List[Tuple[dict, float]]) -> List[Tuple[dict, float]]:
        if not pairs:
            return []
        scores = [s for _, s in pairs]
        lo, hi = min(scores), max(scores)
        span = (hi - lo) or 1.0
        return [(doc, (s - lo) / span) for doc, s in pairs]

    # -- full multi-aspect retrieval -----------------------------------------

    def retrieve(
        self,
        constraints: Constraints,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 10,
        include_defaults: bool = True,
    ) -> List[ScoredDoc]:
        """Plan aspects, retrieve+merge each, rerank, and return the top-K."""

        aspects = self.plan(constraints, include_defaults=include_defaults)
        if not aspects:
            return []

        pool: Dict[str, ScoredDoc] = {}
        for aspect in aspects:
            for doc, score in self.hybrid_search(aspect.text, mode):
                # Sum of normalized per-aspect similarities: rewards documents
                # relevant to multiple aspects while preserving absolute strength.
                weighted = aspect.weight * score
                existing = pool.get(doc["id"])
                if existing is None:
                    pool[doc["id"]] = ScoredDoc(
                        document=doc, score=weighted, semantic=score,
                        matched_aspects=[aspect.kind],
                    )
                else:
                    existing.score += weighted
                    existing.semantic = max(existing.semantic, score)
                    existing.matched_aspects.append(aspect.kind)

        scored = self._rerank(list(pool.values()), constraints)
        scored = self._apply_exclusions(scored, constraints)
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_k]

    def _rerank(self, docs: List[ScoredDoc], constraints: Constraints) -> List[ScoredDoc]:
        """Add deterministic metadata boosts on top of aggregated aspect scores."""

        query_tokens = self._constraint_tokens(constraints)
        target_levels = set()
        if constraints.seniority:
            target_levels = {j.lower() for j in _SENIORITY_TO_JOBLEVELS.get(constraints.seniority, [])}

        # Languages the query explicitly targets (canonical, lowercased).
        requested_langs = {lang.lower() for lang in constraints.programming_languages}

        for scored in docs:
            meta = scored.document["metadata"]
            boost = 0.0

            # Lexical overlap with grounded keywords + aliases.
            terms: set[str] = set()
            for phrase in meta.get("keywords", []):
                terms |= token_set(phrase)
            for phrase in scored.document.get("search_aliases", []):
                terms |= token_set(phrase)
            boost += _B_LEXICAL * len(query_tokens & terms)

            # Requested assessment types matching the document's codes.
            codes = set(meta.get("test_type_codes", []))
            for flag, _text, code in _TYPE_ASPECTS:
                if getattr(constraints, flag) and code in codes:
                    boost += _B_TYPE_STRONG if code in {"P", "A"} else _B_TYPE_WEAK

            # Seniority aligned with the document's job levels.
            if target_levels and target_levels & {j.lower() for j in meta.get("job_levels", [])}:
                boost += _B_JOBLEVEL

            # Multi-aspect coverage (distinct aspect kinds matched).
            boost += _B_COVERAGE * (len(set(scored.matched_aspects)) - 1)

            adjust = min(boost, _B_CAP)

            # Language mismatch: demote a language-specific assessment when the
            # query asked for other language(s) and none of them match. The
            # document's language is read from its own name, so "Java" and
            # "JavaScript" are treated as distinct terms and JavaScript is only
            # spared when the query itself mentions it.
            if requested_langs:
                doc_langs = self._document_languages(scored.name)
                if doc_langs and doc_langs.isdisjoint(requested_langs):
                    adjust -= _P_LANG_MISMATCH

            scored.boost = round(adjust, 4)
            scored.score += scored.boost
        return docs

    @staticmethod
    def _document_languages(name: str) -> set[str]:
        """Programming languages a document is specifically about (from its name).

        Grounded in the catalogue: matches the language vocabulary against the
        assessment's own name using word boundaries, so ``Java`` never fires
        inside ``JavaScript``. Empty for non-language-specific assessments.
        """

        return {lang.lower() for lang in find_mapped(name, PROGRAMMING_LANGUAGES)}

    @staticmethod
    def _apply_exclusions(docs: List[ScoredDoc], constraints: Constraints) -> List[ScoredDoc]:
        """Drop documents whose name matches a refinement forced-exclude term."""

        if not constraints.forced_exclude:
            return docs
        excludes = [e.lower() for e in constraints.forced_exclude]
        return [d for d in docs if not any(e in d.name.lower() for e in excludes)]

    @staticmethod
    def _constraint_tokens(constraints: Constraints) -> set[str]:
        blob = " ".join(
            unique_preserve(
                constraints.roles
                + constraints.all_skill_terms()
                + constraints.industries
                + ([constraints.seniority] if constraints.seniority else [])
            )
        )
        return token_set(blob)

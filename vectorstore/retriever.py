"""Reusable semantic retriever over the SHL catalogue.

Orchestration is deliberately ``search -> filter -> rerank``:

1. **search**  — semantic Top-K from FAISS (cosine on normalized vectors).
2. **filter**  — hard metadata constraints (test_type, languages, duration...).
3. **rerank**  — lightweight, deterministic, metadata-based score boosts.

No LLM is used anywhere in this layer. The class loads all artifacts once and
can be reused across requests; it holds no per-query state.
"""

from __future__ import annotations

import logging
import os
import pickle
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional, Sequence

import faiss
import numpy as np
from vectorstore.onnx_encoder import OnnxSentenceEncoder

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX = _DIR / "faiss.index"
DEFAULT_METADATA = _DIR / "metadata.pkl"

DEFAULT_TOP_K = 20

# Deterministic rerank boosts. Kept small so semantic similarity (cosine in
# [-1, 1], typically ~0.2-0.6 here) stays the dominant signal and boosts only
# break ties / lift unambiguous lexical matches.
_BOOST_TERM = 0.02       # per query token matching a keyword/alias token
_BOOST_JOB_LEVEL = 0.03  # per job level named in the query
_BOOST_NAME = 0.04       # per meaningful query token appearing in the name
_BOOST_CAP = 0.30        # ceiling on total boost for any one document

# Tokens too generic to count as a meaningful name/lexical match.
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "for", "to", "of", "and", "or", "with", "in", "on",
        "we", "i", "need", "hiring", "hire", "assessment", "assessments", "test",
        "tests", "role", "candidate", "candidates", "new", "level", "who",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")


@dataclass
class RetrievalResult:
    """One scored result: the underlying document plus scores."""

    document: dict
    score: float                 # current (possibly reranked) score
    semantic_score: float        # original cosine score
    boost: float = 0.0

    @property
    def name(self) -> str:
        return self.document["name"]

    @property
    def url(self) -> str:
        return self.document["url"]

    @property
    def metadata(self) -> dict:
        return self.document["metadata"]


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class Retriever:
    """Semantic retriever with metadata filtering and deterministic reranking."""

    def __init__(
        self,
        index: faiss.Index,
        documents: List[dict],
        model: SentenceTransformer | OnnxSentenceEncoder,
        model_name: str,
    ) -> None:
        self._index = index
        self._documents = documents
        self._encode = (
            model.encode
            if isinstance(model, OnnxSentenceEncoder)
            else partial(model.encode, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        )
        self.model_name = model_name

    @property
    def documents(self) -> List[dict]:
        """Read-only access to the indexed documents (aligned to index rows)."""

        return self._documents

    # -- construction ---------------------------------------------------------

    @classmethod
    def load(
        cls,
        index_path: Path = DEFAULT_INDEX,
        metadata_path: Path = DEFAULT_METADATA,
        model: Optional[SentenceTransformer] = None,
    ) -> "Retriever":
        """Load index + documents + embedding model from disk.

        ``model`` can be injected (e.g. shared with the embed step or a test
        double); otherwise the model named in ``metadata.pkl`` is loaded.
        """

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Missing index artifacts. Run `python -m vectorstore.embed` first "
                f"(looked for {index_path} and {metadata_path})."
            )

        index = faiss.read_index(str(index_path))
        with metadata_path.open("rb") as fh:
            payload = pickle.load(fh)

        documents = payload["documents"]
        model_name = payload["model_name"]
        if index.ntotal != len(documents):
            raise ValueError(
                f"Index/metadata mismatch: index has {index.ntotal} vectors "
                f"but metadata has {len(documents)} documents."
            )

        if model is None:
            model_dir = os.environ.get("SHL_ONNX_MODEL_DIR")
            if model_dir:
                if model_name not in {"all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2"}:
                    raise ValueError("The configured ONNX encoder requires a MiniLM-L6-v2 index.")
                model = OnnxSentenceEncoder(Path(model_dir))
            else:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(model_name)
        logger.info("Retriever loaded: %d docs, model=%s", len(documents), model_name)
        return cls(index, documents, model, model_name)

    # -- stage 1: semantic search --------------------------------------------

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> List[RetrievalResult]:
        """Return the Top-K semantically nearest documents for ``query``."""

        if not query or not query.strip():
            return []
        top_k = min(top_k, self._index.ntotal)
        vector = self._encode([query]).astype(np.float32, copy=False)
        scores, indices = self._index.search(vector, top_k)

        results: List[RetrievalResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:  # FAISS pads with -1 when fewer than top_k exist
                continue
            document = self._documents[idx]
            results.append(RetrievalResult(document=document, score=float(score), semantic_score=float(score)))
        return results

    # -- stage 2: metadata filtering -----------------------------------------

    @staticmethod
    def filter(
        results: Sequence[RetrievalResult],
        *,
        test_type: Optional[Sequence[str]] = None,
        categories: Optional[Sequence[str]] = None,
        job_levels: Optional[Sequence[str]] = None,
        languages: Optional[Sequence[str]] = None,
        remote_support: Optional[bool] = None,
        adaptive: Optional[bool] = None,
        max_duration: Optional[int] = None,
        min_duration: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Keep only results satisfying every provided constraint.

        List constraints use case-insensitive "any-overlap" matching. Duration
        bounds treat an unknown (None) duration as *passing*, so untimed items
        are never silently dropped by a max-duration filter.
        """

        def _lower(values: Optional[Sequence[str]]) -> Optional[set[str]]:
            return {v.lower() for v in values} if values else None

        want_type = _lower(test_type)
        want_cat = _lower(categories)
        want_job = _lower(job_levels)
        want_lang = _lower(languages)

        kept: List[RetrievalResult] = []
        for result in results:
            meta = result.metadata

            if want_type and not want_type & {c.lower() for c in meta.get("test_type_codes", [])}:
                continue
            if want_cat and not want_cat & {c.lower() for c in meta.get("categories", [])}:
                continue
            if want_job and not want_job & {c.lower() for c in meta.get("job_levels", [])}:
                continue
            if want_lang and not want_lang & {c.lower() for c in meta.get("languages", [])}:
                continue
            if remote_support is not None and bool(meta.get("remote_support")) != remote_support:
                continue
            if adaptive is not None and bool(meta.get("adaptive")) != adaptive:
                continue

            duration = meta.get("duration_minutes")
            if duration is not None:
                if max_duration is not None and duration > max_duration:
                    continue
                if min_duration is not None and duration < min_duration:
                    continue

            kept.append(result)
        return kept

    # -- stage 3: deterministic rerank ---------------------------------------

    def rerank(self, query: str, results: Sequence[RetrievalResult]) -> List[RetrievalResult]:
        """Apply metadata-based deterministic boosts and re-sort.

        Boosts (all additive, capped): query tokens overlapping a document's
        grounded keywords/aliases, job levels named in the query, and query
        tokens appearing in the assessment name. No LLM, fully reproducible.
        """

        query_tokens = _tokenize(query)
        meaningful = query_tokens - _STOPWORDS

        reranked: List[RetrievalResult] = []
        for result in results:
            meta = result.metadata
            boost = 0.0

            # Lexical overlap with grounded keywords + aliases.
            term_tokens: set[str] = set()
            for phrase in meta.get("keywords", []):
                term_tokens |= _tokenize(phrase)
            for phrase in result.document.get("search_aliases", []):
                term_tokens |= _tokenize(phrase)
            boost += _BOOST_TERM * len(meaningful & term_tokens)

            # Job level explicitly named in the query.
            for level in meta.get("job_levels", []):
                if level.lower() in query.lower():
                    boost += _BOOST_JOB_LEVEL

            # Assessment name tokens present in the query.
            name_tokens = _tokenize(result.name) - _STOPWORDS
            boost += _BOOST_NAME * len(meaningful & name_tokens)

            boost = min(boost, _BOOST_CAP)
            reranked.append(
                RetrievalResult(
                    document=result.document,
                    score=result.semantic_score + boost,
                    semantic_score=result.semantic_score,
                    boost=round(boost, 4),
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked

    # -- convenience orchestration -------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        *,
        rerank: bool = True,
        **filters: object,
    ) -> List[RetrievalResult]:
        """Full pipeline: search -> filter -> (optional) rerank.

        Retrieves a wider candidate pool before filtering so hard constraints do
        not starve the final list.
        """

        candidates = self.search(query, top_k=max(top_k, DEFAULT_TOP_K))
        if filters:
            candidates = self.filter(candidates, **filters)  # type: ignore[arg-type]
        if rerank:
            candidates = self.rerank(query, candidates)
        return candidates[:top_k]

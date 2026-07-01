"""Lightweight, dependency-free BM25 keyword index.

Provides the lexical half of hybrid retrieval. Implemented in-house (no external
BM25 dependency) so the stack stays minimal and the ranking is fully transparent
and deterministic. Built in-memory from the retrieval documents at load time —
377 docs is trivial, so no persisted artifact is needed.

Each document's "field text" combines the signals a keyword query should hit:
name, categories, grounded keywords, search aliases, and description.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

_TOKEN_RE = re.compile(r"[a-z0-9+#.]+")

# Standard Okapi BM25 parameters.
_K1 = 1.5
_B = 0.75


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _document_text(doc: dict) -> str:
    """Concatenate the fields a lexical query should match against."""

    meta = doc.get("metadata", {})
    parts = [
        doc.get("name", ""),
        " ".join(meta.get("categories", [])),
        " ".join(meta.get("keywords", [])),
        " ".join(doc.get("search_aliases", [])),
        # Description is included but naturally down-weighted by BM25 length norm.
        doc.get("retrieval_text", ""),
    ]
    return " ".join(parts)


class BM25Index:
    """An in-memory BM25 index aligned to a document list."""

    def __init__(self, documents: List[dict]) -> None:
        self._documents = documents
        self._doc_tokens: List[List[str]] = [_tokenize(_document_text(d)) for d in documents]
        self._doc_len: List[int] = [len(t) for t in self._doc_tokens]
        self._avgdl: float = (sum(self._doc_len) / len(self._doc_len)) if self._doc_len else 0.0
        self._term_freqs: List[Counter] = [Counter(t) for t in self._doc_tokens]
        self._idf: Dict[str, float] = self._compute_idf()

    def _compute_idf(self) -> Dict[str, float]:
        n_docs = len(self._documents)
        doc_freq: Counter = Counter()
        for tokens in self._doc_tokens:
            doc_freq.update(set(tokens))
        # BM25 idf with +1 smoothing to keep values non-negative.
        return {
            term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
            for term, df in doc_freq.items()
        }

    def search(self, query: str, top_k: int = 20) -> List[Tuple[int, float]]:
        """Return ``(doc_index, score)`` pairs for the top-K lexical matches.

        Scores are min-max normalized to ``[0, 1]`` so they can be combined with
        cosine similarity in the hybrid merge on a comparable scale.
        """

        query_terms = _tokenize(query)
        if not query_terms or not self._documents:
            return []

        scores: List[float] = []
        for idx in range(len(self._documents)):
            freqs = self._term_freqs[idx]
            dl = self._doc_len[idx]
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + _K1 * (1 - _B + _B * (dl / self._avgdl if self._avgdl else 0))
                score += idf * (tf * (_K1 + 1)) / denom
            scores.append(score)

        ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
        ranked = [(i, s) for i, s in ranked if s > 0][:top_k]
        if not ranked:
            return []

        max_score = ranked[0][1] or 1.0
        return [(i, s / max_score) for i, s in ranked]

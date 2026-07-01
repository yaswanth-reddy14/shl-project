"""Embed retrieval documents and build the FAISS index.

Pipeline: load ``retrieval_documents.json`` -> embed each ``retrieval_text``
with ``all-MiniLM-L6-v2`` -> L2-normalize -> build a cosine (inner-product)
FAISS index -> persist all artifacts.

We embed *only* ``retrieval_text`` (never raw JSON), so the vector reflects the
curated, grounded description of each assessment.

Persisted artifacts (all in ``vectorstore/``):
    faiss.index               the searchable index (inner product on unit vectors)
    embeddings.npy            the raw float32 embedding matrix (N x D)
    metadata.pkl              index-row -> document mapping + model info
    retrieval_documents.json  (input, already present)

Run with:  python -m vectorstore.embed
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import time
from pathlib import Path
from typing import List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_DIR = Path(__file__).resolve().parent
DEFAULT_DOCUMENTS = _DIR / "retrieval_documents.json"
DEFAULT_INDEX = _DIR / "faiss.index"
DEFAULT_EMBEDDINGS = _DIR / "embeddings.npy"
DEFAULT_METADATA = _DIR / "metadata.pkl"

MODEL_NAME = "all-MiniLM-L6-v2"


def load_documents(path: Path) -> List[dict]:
    """Load the retrieval documents produced in Phase 3."""

    documents = json.loads(path.read_text(encoding="utf-8"))
    if not documents:
        raise ValueError(f"No documents found in {path}.")
    logger.info("Loaded %d retrieval documents from %s", len(documents), path)
    return documents


def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    """Encode texts into L2-normalized float32 vectors.

    Normalization makes inner product equivalent to cosine similarity, so the
    FAISS ``IndexFlatIP`` returns cosine scores directly.
    """

    embeddings = model.encode(
        texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embeddings.astype(np.float32)


def build_index(embeddings: np.ndarray) -> faiss.Index:
    """Build a flat cosine-similarity index.

    ``IndexFlatIP`` is exact (no recall loss) and trivially fast for a catalogue
    of a few hundred items — the right complexity/accuracy trade-off here.
    """

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def persist(
    documents: List[dict],
    embeddings: np.ndarray,
    index: faiss.Index,
    *,
    index_path: Path,
    embeddings_path: Path,
    metadata_path: Path,
    build_seconds: float,
) -> None:
    """Write all artifacts to disk, preserving the row -> document mapping."""

    faiss.write_index(index, str(index_path))
    np.save(embeddings_path, embeddings)

    # metadata.pkl is the source of truth for "FAISS row i -> which document".
    payload = {
        "model_name": MODEL_NAME,
        "embedding_dim": int(embeddings.shape[1]),
        "num_vectors": int(embeddings.shape[0]),
        "build_seconds": round(build_seconds, 3),
        "documents": documents,  # aligned 1:1 with index rows / embeddings rows
    }
    with metadata_path.open("wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    logger.info("Wrote index=%s embeddings=%s metadata=%s", index_path, embeddings_path, metadata_path)


def run(documents_path: Path, index_path: Path, embeddings_path: Path, metadata_path: Path) -> dict:
    """Full embed + index build. Returns a stats dict for reporting."""

    documents = load_documents(documents_path)
    texts = [doc["retrieval_text"] for doc in documents]

    logger.info("Loading model %s ...", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    start = time.perf_counter()
    embeddings = embed_texts(model, texts)
    index = build_index(embeddings)
    build_seconds = time.perf_counter() - start

    persist(
        documents,
        embeddings,
        index,
        index_path=index_path,
        embeddings_path=embeddings_path,
        metadata_path=metadata_path,
        build_seconds=build_seconds,
    )

    stats = {
        "model_name": MODEL_NAME,
        "num_vectors": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "build_seconds": round(build_seconds, 3),
        "embeddings_bytes": int(embeddings.nbytes),
        "faiss_index_bytes": index_path.stat().st_size,
    }
    logger.info("Embedding complete: %s", json.dumps(stats))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed documents and build the FAISS index.")
    parser.add_argument("--documents", type=Path, default=DEFAULT_DOCUMENTS)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run(args.documents, args.index, args.embeddings, args.metadata)


if __name__ == "__main__":
    main()

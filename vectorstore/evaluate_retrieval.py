"""Offline retrieval evaluation + failure analysis.

Parses the public sample conversations dynamically (no hardcoded answers) into a
query (the persona's user turns) and an expected shortlist (URLs in the final
table), then measures Recall@{1,5,10} for three retrieval strategies:

    A. single-query   — one embedded query (Phase 4 baseline)
    B. multi-aspect   — decompose constraints, retrieve each aspect (semantic)
    C. hybrid         — multi-aspect with semantic + BM25 fusion (Phase 5)

It also writes ``retrieval_failure_report.json`` describing, per trace, which
expected assessments were missed and the likely reason — the input to further
retrieval tuning.

Run with:  python -m vectorstore.evaluate_retrieval
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import statistics
from pathlib import Path
from typing import Callable, Dict, List, Sequence

from agent.constraints import ConstraintExtractor
from agent.planner import MultiAspectPlanner, RetrievalMode
from vectorstore.bm25 import BM25Index
from vectorstore.retriever import DEFAULT_INDEX, DEFAULT_METADATA, Retriever

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACES_DIR = _ROOT / "data" / "sample_conversations"
DEFAULT_FAILURE_REPORT = _ROOT / "vectorstore" / "retrieval_failure_report.json"

_URL_RE = re.compile(r"https://www\.shl\.com/products/product-catalog/view/[A-Za-z0-9._%-]+/?")
_K_VALUES = (1, 5, 10)


# --- trace parsing ----------------------------------------------------------

def normalize_url(url: str) -> str:
    url = url.strip().strip("<>").strip()
    if not url.endswith("/"):
        url += "/"
    return url.lower()


def parse_trace(path: Path) -> Dict[str, object]:
    """Extract ``{name, query, expected_urls}`` from one trace markdown file."""

    text = path.read_text(encoding="utf-8")

    user_lines: List[str] = []
    in_user = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("**User**"):
            in_user = True
            continue
        if stripped.startswith("**Agent**"):
            in_user = False
            continue
        if in_user and stripped.startswith(">"):
            user_lines.append(stripped.lstrip("> ").strip())
    query = " ".join(u for u in user_lines if u)

    table_blocks: List[List[str]] = []
    current: List[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("|"):
            current.append(line)
        elif current:
            table_blocks.append(current)
            current = []
    if current:
        table_blocks.append(current)

    expected: List[str] = []
    if table_blocks:
        expected = [normalize_url(u) for u in _URL_RE.findall("\n".join(table_blocks[-1]))]

    return {"name": path.stem, "query": query, "expected_urls": sorted(set(expected))}


def recall_at_k(retrieved_urls: Sequence[str], expected_urls: Sequence[str], k: int) -> float:
    if not expected_urls:
        return 0.0
    top_k = {normalize_url(u) for u in retrieved_urls[:k]}
    hits = sum(1 for e in expected_urls if e in top_k)
    return hits / len(expected_urls)


# --- strategies -------------------------------------------------------------

def _build_components(index_path: Path, metadata_path: Path):
    retriever = Retriever.load(index_path=index_path, metadata_path=metadata_path)
    documents = retriever.documents
    planner = MultiAspectPlanner(retriever, BM25Index(documents), documents)
    extractor = ConstraintExtractor()
    url_to_doc = {normalize_url(d["url"]): d for d in documents}
    return retriever, planner, extractor, url_to_doc


def _strategies(retriever: Retriever, planner: MultiAspectPlanner, extractor: ConstraintExtractor) -> Dict[str, Callable[[str], List[str]]]:
    """Return name -> function(query) -> ranked list of URLs."""

    def single_query(query: str) -> List[str]:
        return [r.url for r in retriever.retrieve(query, top_k=10)]

    def multi_aspect(query: str) -> List[str]:
        constraints = extractor.extract(query)
        return [r.url for r in planner.retrieve(constraints, mode=RetrievalMode.SEMANTIC, top_k=10)]

    def hybrid(query: str) -> List[str]:
        constraints = extractor.extract(query)
        return [r.url for r in planner.retrieve(constraints, mode=RetrievalMode.HYBRID, top_k=10)]

    return {"single_query": single_query, "multi_aspect": multi_aspect, "hybrid": hybrid}


def evaluate_strategies(traces: List[Dict[str, object]], strategies: Dict[str, Callable[[str], List[str]]]) -> Dict[str, Dict[str, float]]:
    """Mean Recall@K per strategy across all traces."""

    summary: Dict[str, Dict[str, float]] = {}
    for name, fn in strategies.items():
        recalls: Dict[int, List[float]] = {k: [] for k in _K_VALUES}
        for trace in traces:
            urls = fn(str(trace["query"]))
            for k in _K_VALUES:
                recalls[k].append(recall_at_k(urls, trace["expected_urls"], k))  # type: ignore[arg-type]
        summary[name] = {f"@{k}": round(statistics.mean(recalls[k]), 3) for k in _K_VALUES}
    return summary


# --- failure analysis -------------------------------------------------------

def _failure_reason(doc: dict, query: str) -> Dict[str, str]:
    """Heuristic explanation for why an expected doc was not retrieved."""

    name = doc["name"].lower()
    if any(w in name for w in ("report", "profile", "narrative", "development")):
        return {
            "likely_reason": "Output/report variant of an instrument, not a role-skill match.",
            "possible_improvement": "Link report variants to their parent instrument and co-retrieve.",
        }
    if any(w in name for w in ("opq32r", "verify")):
        return {
            "likely_reason": "Default personality/cognitive add-on not surfaced by role query.",
            "possible_improvement": "Ensure default personality/cognitive aspects are always planned.",
        }
    codes = set(doc["metadata"].get("test_type_codes", []))
    if codes & {"S", "B"}:
        return {
            "likely_reason": "Simulation/situational item weakly matched by keyword query.",
            "possible_improvement": "Add simulation/SJT aspect synonyms to the planner and keywords.",
        }
    return {
        "likely_reason": "Semantic/vocabulary gap between query wording and catalogue text.",
        "possible_improvement": "Extend constraint vocabulary or search aliases for these terms.",
    }


def build_failure_report(
    traces: List[Dict[str, object]],
    hybrid_fn: Callable[[str], List[str]],
    url_to_doc: Dict[str, dict],
) -> List[dict]:
    """Per-trace record of missed expected assessments and likely reasons."""

    report: List[dict] = []
    for trace in traces:
        query = str(trace["query"])
        retrieved = [normalize_url(u) for u in hybrid_fn(query)]
        expected = list(trace["expected_urls"])  # type: ignore[arg-type]
        missing = [u for u in expected if u not in set(retrieved)]
        if not missing:
            continue

        missing_details = []
        for url in missing:
            doc = url_to_doc.get(url)
            entry = {"url": url, "name": doc["name"] if doc else "(not in catalog)"}
            entry.update(_failure_reason(doc, query) if doc else {
                "likely_reason": "Expected URL is not present in the scraped catalogue.",
                "possible_improvement": "Confirm catalogue completeness for this product.",
            })
            missing_details.append(entry)

        report.append(
            {
                "conversation_id": trace["name"],
                "num_expected": len(expected),
                "num_missing": len(missing),
                "expected_assessments": [url_to_doc.get(u, {}).get("name", u) for u in expected],
                "retrieved_assessments": [url_to_doc.get(u, {}).get("name", u) for u in retrieved],
                "missing_assessments": missing_details,
            }
        )
    return report


# --- entry point ------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval strategies + failure analysis.")
    parser.add_argument("--traces", type=Path, default=DEFAULT_TRACES_DIR)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--failure-report", type=Path, default=DEFAULT_FAILURE_REPORT)
    parser.add_argument("--log-level", default="WARNING")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.WARNING),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    traces = [parse_trace(p) for p in sorted(args.traces.glob("*.md"))]
    if not traces:
        raise FileNotFoundError(f"No traces in {args.traces}")

    retriever, planner, extractor, url_to_doc = _build_components(args.index, args.metadata)
    strategies = _strategies(retriever, planner, extractor)

    summary = evaluate_strategies(traces, strategies)
    print("\n=== Recall@K by strategy (mean over %d traces) ===" % len(traces))
    for name, scores in summary.items():
        print(f"  {name:14} R@1={scores['@1']:.3f}  R@5={scores['@5']:.3f}  R@10={scores['@10']:.3f}")

    report = build_failure_report(traces, strategies["hybrid"], url_to_doc)
    args.failure_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    total_missing = sum(r["num_missing"] for r in report)
    print(f"\nFailure report: {len(report)} traces with misses, {total_missing} missing items "
          f"-> {args.failure_report}")


if __name__ == "__main__":
    main()

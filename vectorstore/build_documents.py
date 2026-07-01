"""Build retrieval documents from the clean catalogue.

Reads ``scraper/catalog.json`` and produces ``vectorstore/retrieval_documents.json``:
one document per assessment with an embedding-ready ``retrieval_text`` and a
preserved ``metadata`` block for filtering. No embeddings are generated here.

Run with:  python -m vectorstore.build_documents
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import List, Tuple

from vectorstore import keyword_rules

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG = _ROOT / "scraper" / "catalog.json"
DEFAULT_OUTPUT = _ROOT / "vectorstore" / "retrieval_documents.json"

# Cap languages inside retrieval_text so a 39-language list doesn't dilute the
# semantic signal. The full list is always preserved in metadata.
_LANG_CAP = 8


def _source_text(item: dict) -> str:
    """Concatenated, lowercased text the keyword rules match against."""

    parts = [
        item.get("name", ""),
        item.get("description", ""),
        " ".join(item.get("categories", [])),
        " ".join(item.get("job_levels", [])),
    ]
    return " ".join(p for p in parts if p).lower()


def _languages_phrase(languages: List[str]) -> str:
    """Human phrase for languages, capped with an 'and N more' suffix."""

    if not languages:
        return ""
    shown = languages[:_LANG_CAP]
    remainder = len(languages) - len(shown)
    phrase = ", ".join(shown)
    if remainder > 0:
        phrase += f" and {remainder} more"
    return phrase


def _field_or(value: str, default: str = "Not specified") -> str:
    """Return the value or a readable placeholder for empty fields."""

    return value if value else default


def build_retrieval_text(item: dict, keywords: List[str]) -> str:
    """Compose the structured, labelled block used for embedding.

    A sectioned "field: value" layout (rather than one long paragraph) gives the
    sentence-transformer clean, consistent anchors for each attribute, which
    improves semantic separation between assessments. Every value is grounded in
    the assessment's own catalogue fields; the only added terms are the grounded
    keywords, explicitly labelled as related roles/skills — never asserted facts.
    """

    duration = item.get("duration_label") or (
        f"about {item['duration_minutes']} minutes" if item.get("duration_minutes") else "Variable"
    )

    sections = [
        ("Assessment", item["name"]),
        ("Description", _field_or(item.get("description", ""), "Not provided.")),
        ("Categories", _field_or(", ".join(item.get("categories", [])))),
        ("Test Type", _field_or(item.get("test_type", ""))),
        ("Job Levels", _field_or(", ".join(item.get("job_levels", [])))),
        ("Languages", _field_or(_languages_phrase(item.get("languages", [])))),
        ("Duration", duration),
        ("Remote Support", "Yes" if item.get("remote_support") else "No"),
        ("Adaptive", "Yes" if item.get("adaptive") else "No"),
        ("Grounded Keywords", _field_or(", ".join(keywords), "None")),
    ]
    return "\n\n".join(f"{label}:\n{value}" for label, value in sections)


def build_document(item: dict) -> Tuple[dict, List[str]]:
    """Return ``(document, fired_triggers)`` for a single catalogue item."""

    source_text = _source_text(item)
    keywords, fired = keyword_rules.expand(source_text)
    search_aliases = keyword_rules.expand_aliases(source_text)
    retrieval_text = build_retrieval_text(item, keywords)

    document = {
        "id": item["id"],
        "name": item["name"],
        "url": item["url"],
        "retrieval_text": retrieval_text,
        "search_aliases": search_aliases,
        "metadata": {
            "test_type": item.get("test_type", ""),
            "test_type_codes": item.get("test_type_codes", []),
            "categories": item.get("categories", []),
            "description": item.get("description", ""),
            "job_levels": item.get("job_levels", []),
            "languages": item.get("languages", []),
            "remote_support": item.get("remote_support", False),
            "adaptive": item.get("adaptive", False),
            "duration_minutes": item.get("duration_minutes"),
            "duration_label": item.get("duration_label", ""),
            "keywords": keywords,
        },
    }
    return document, fired


def build_all(catalog: List[dict]) -> Tuple[List[dict], dict]:
    """Build every document and compute validation statistics."""

    documents: List[dict] = []
    lengths: List[int] = []
    trigger_counter: Counter = Counter()
    keyword_counts: List[int] = []
    alias_counts: List[int] = []
    missing = Counter()

    for item in catalog:
        document, fired = build_document(item)
        documents.append(document)

        text_len = len(document["retrieval_text"])
        lengths.append(text_len)
        trigger_counter.update(fired)

        meta = document["metadata"]
        keyword_counts.append(len(meta["keywords"]))
        alias_counts.append(len(document["search_aliases"]))
        if not item.get("description"):
            missing["description"] += 1
        if not meta["languages"]:
            missing["languages"] += 1
        if not meta["job_levels"]:
            missing["job_levels"] += 1
        if meta["duration_minutes"] is None:
            missing["duration_minutes"] += 1
        if not meta["keywords"]:
            missing["keywords"] += 1

    longest = max(documents, key=lambda d: len(d["retrieval_text"]))
    shortest = min(documents, key=lambda d: len(d["retrieval_text"]))
    docs_with_kw = sum(1 for c in keyword_counts if c > 0)

    stats = {
        "total_documents": len(documents),
        "retrieval_text_length": {
            "average_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0,
            "min_chars": min(lengths) if lengths else 0,
            "max_chars": max(lengths) if lengths else 0,
            "longest_document": {"id": longest["id"], "name": longest["name"], "chars": len(longest["retrieval_text"])},
            "shortest_document": {"id": shortest["id"], "name": shortest["name"], "chars": len(shortest["retrieval_text"])},
        },
        "missing_metadata_counts": dict(missing),
        "keyword_expansion": {
            "documents_with_keywords": docs_with_kw,
            "documents_without_keywords": len(documents) - docs_with_kw,
            "total_keywords_added": sum(keyword_counts),
            "avg_keywords_per_document": round(sum(keyword_counts) / len(keyword_counts), 2) if keyword_counts else 0,
            "top_triggers": dict(trigger_counter.most_common(15)),
        },
        "search_aliases": {
            "documents_with_aliases": sum(1 for c in alias_counts if c > 0),
            "total_aliases_added": sum(alias_counts),
            "avg_aliases_per_document": round(sum(alias_counts) / len(alias_counts), 2) if alias_counts else 0,
        },
    }
    return documents, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build retrieval documents from catalog.json.")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    documents, stats = build_all(catalog)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote %d retrieval documents to %s", len(documents), args.output)
    logger.info("Validation stats:\n%s", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

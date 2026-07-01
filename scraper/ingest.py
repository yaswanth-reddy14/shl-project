"""Catalog ingestion pipeline.

Transforms the provided raw catalogue into a clean ``catalog.json`` plus a
``catalog_summary.json`` of statistics. Pipeline stages, in order:

    load -> validate -> filter(status=ok) -> validate URL -> dedupe
         -> normalize -> emit outputs + summary

Every dropped or duplicate record is counted and logged with a reason, so the
run is auditable and never silently loses data.

Run with:  python -m scraper.ingest
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from pydantic import ValidationError

from scraper.loader import load_raw_records
from scraper.normalize import (
    clean_str_list,
    collapse_whitespace,
    keys_to_test_type,
    normalize_bool,
    normalize_url,
    parse_duration,
    slug_from_url,
)
from scraper.schemas import NormalizedAssessment, RawAssessment

logger = logging.getLogger(__name__)

# Default paths are resolved relative to this file so the pipeline runs the same
# regardless of the current working directory.
_SCRAPER_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = _SCRAPER_DIR / "raw_catalog.json"
DEFAULT_CATALOG = _SCRAPER_DIR / "catalog.json"
DEFAULT_SUMMARY = _SCRAPER_DIR / "catalog_summary.json"


@dataclass
class IngestStats:
    """Auditable counters accumulated during a pipeline run."""

    total_input: int = 0
    kept: int = 0
    dropped_invalid_schema: int = 0
    dropped_non_ok_status: int = 0
    dropped_invalid_url: int = 0
    duplicates_removed: int = 0
    unmapped_categories: Counter = field(default_factory=Counter)

    @property
    def total_dropped(self) -> int:
        return (
            self.dropped_invalid_schema
            + self.dropped_non_ok_status
            + self.dropped_invalid_url
            + self.duplicates_removed
        )


def _normalize_record(raw: RawAssessment, url: str, stats: IngestStats) -> NormalizedAssessment:
    """Turn a validated raw record + canonical URL into the clean model."""

    categories = clean_str_list(raw.keys)
    codes, unmapped = keys_to_test_type(categories)
    for category in unmapped:
        stats.unmapped_categories[category] += 1

    minutes, duration_label = parse_duration(raw.duration, raw.duration_raw)
    languages = clean_str_list(raw.languages)

    return NormalizedAssessment(
        id=raw.entity_id,
        name=collapse_whitespace(raw.name),
        url=url,
        slug=slug_from_url(url),
        test_type=",".join(codes),
        test_type_codes=codes,
        categories=categories,
        description=collapse_whitespace(raw.description),
        duration_minutes=minutes,
        duration_label=duration_label,
        job_levels=clean_str_list(raw.job_levels),
        languages=languages,
        language_count=len(languages),
        remote_support=normalize_bool(raw.remote),
        adaptive=normalize_bool(raw.adaptive),
    )


def run_pipeline(records: List[dict]) -> tuple[List[NormalizedAssessment], IngestStats]:
    """Execute all pipeline stages and return ``(items, stats)``."""

    stats = IngestStats(total_input=len(records))
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    items: List[NormalizedAssessment] = []

    for index, record in enumerate(records):
        # 1. Schema validation — a bad record is dropped, not fatal.
        try:
            raw = RawAssessment.model_validate(record)
        except ValidationError as exc:
            stats.dropped_invalid_schema += 1
            logger.warning("Record #%d failed schema validation: %s", index, exc.errors())
            continue

        # 2. Keep only successfully scraped records.
        if raw.status.strip().lower() != "ok":
            stats.dropped_non_ok_status += 1
            logger.debug("Dropping %s (status=%s)", raw.entity_id, raw.status)
            continue

        # 3. URL must be a valid on-catalog Individual Test Solution link.
        url = normalize_url(raw.link)
        if url is None:
            stats.dropped_invalid_url += 1
            logger.warning("Dropping %s (invalid URL: %r)", raw.entity_id, raw.link)
            continue

        # 4. De-duplicate on stable identifiers only (entity_id, canonical URL).
        #    We deliberately do NOT dedupe on name: distinct products can share a
        #    display name (e.g. "C Programming" variants have different ids/URLs).
        if raw.entity_id in seen_ids or url in seen_urls:
            stats.duplicates_removed += 1
            logger.debug("Dropping duplicate %s (%s)", raw.entity_id, url)
            continue
        seen_ids.add(raw.entity_id)
        seen_urls.add(url)

        # 5. Normalize into the clean, API-ready model.
        items.append(_normalize_record(raw, url, stats))

    stats.kept = len(items)
    items.sort(key=lambda a: a.name.lower())
    return items, stats


def build_summary(items: List[NormalizedAssessment], stats: IngestStats) -> dict:
    """Compute the summary-statistics document from the clean catalogue."""

    test_type_counts: Counter = Counter()
    category_counts: Counter = Counter()
    language_counts: Counter = Counter()
    job_level_counts: Counter = Counter()
    remote = adaptive = 0

    for item in items:
        for code in item.test_type_codes:
            test_type_counts[code] += 1
        for category in item.categories:
            category_counts[category] += 1
        for language in item.languages:
            language_counts[language] += 1
        for level in item.job_levels:
            job_level_counts[level] += 1
        remote += int(item.remote_support)
        adaptive += int(item.adaptive)

    return {
        "total_assessments": stats.kept,
        "counts": {
            "total_input": stats.total_input,
            "kept": stats.kept,
            "dropped_total": stats.total_dropped,
            "dropped_invalid_schema": stats.dropped_invalid_schema,
            "dropped_non_ok_status": stats.dropped_non_ok_status,
            "dropped_invalid_url": stats.dropped_invalid_url,
            "duplicates_removed": stats.duplicates_removed,
            "remote_supported": remote,
            "adaptive_supported": adaptive,
        },
        "test_types": dict(sorted(test_type_counts.items())),
        "categories": dict(sorted(category_counts.items(), key=lambda kv: -kv[1])),
        "job_levels": dict(sorted(job_level_counts.items(), key=lambda kv: -kv[1])),
        "languages_total_unique": len(language_counts),
        "languages": dict(sorted(language_counts.items(), key=lambda kv: -kv[1])),
        "unmapped_categories": dict(stats.unmapped_categories),
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote %s", path)


def ingest(input_path: Path, catalog_path: Path, summary_path: Path) -> dict:
    """Full run: load → transform → write both outputs. Returns the summary."""

    records = load_raw_records(input_path)
    items, stats = run_pipeline(records)
    summary = build_summary(items, stats)

    _write_json(catalog_path, [item.model_dump() for item in items])
    _write_json(summary_path, summary)

    logger.info(
        "Ingest complete: %d kept / %d input (%d dropped, %d duplicates).",
        stats.kept,
        stats.total_input,
        stats.total_dropped,
        stats.duplicates_removed,
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest the SHL catalogue into clean JSON.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    ingest(args.input, args.catalog, args.summary)


if __name__ == "__main__":
    main()

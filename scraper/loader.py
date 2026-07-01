"""Robust loading of the raw catalogue JSON.

Kept separate from the pipeline so the "read bytes off disk" concern is
isolated and reusable, and so the pipeline can stay focused on transformation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


def load_raw_records(path: Path) -> List[dict]:
    """Load the raw catalogue and return a list of record dicts.

    Accepts either a top-level JSON array or an object wrapping the array under
    a common key (``items``/``records``/``data``/``catalog``), since scrapers
    export both shapes. Raises with a clear message on a missing/empty/malformed
    file so failures are obvious rather than silent.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Raw catalogue not found at {path}. "
            "Save the provided catalogue JSON there and rerun."
        )
    if path.stat().st_size == 0:
        raise ValueError(f"Raw catalogue at {path} is empty (0 bytes).")

    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Scraped catalogues often contain unescaped control characters (raw
        # newlines/tabs inside description fields), which strict JSON rejects.
        # Retry leniently so messy-but-recoverable data still loads; downstream
        # normalization collapses that whitespace anyway.
        logger.warning(
            "Strict JSON parse failed for %s; retrying with strict=False "
            "(unescaped control characters in string values).",
            path,
        )
        data = json.JSONDecoder(strict=False).decode(text)

    if isinstance(data, dict):
        for key in ("items", "records", "data", "catalog", "assessments"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
        else:
            raise ValueError(
                "JSON object did not contain a recognized array key "
                "(items/records/data/catalog/assessments)."
            )

    if not isinstance(data, list):
        raise ValueError("Raw catalogue must be a JSON array of records.")

    logger.info("Loaded %d raw records from %s", len(data), path)
    return data

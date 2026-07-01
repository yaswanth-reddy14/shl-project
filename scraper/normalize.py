"""Pure, reusable normalization helpers.

Every function here is deterministic and side-effect free so it can be unit
tested in isolation and reused by both the ingestion pipeline and (later) the
runtime catalog loader. No function reaches for I/O, config, or globals.

Design note — ``test_type``:
The provided catalogue exposes full category names (``keys``) but not SHL's
single-letter *test type* codes (K/P/A/S/…), which the API contract requires.
We therefore derive the codes from ``keys`` using SHL's published taxonomy. The
mapping is not always 1:1 with SHL's listing badge (e.g. a spoken-language
"Simulations" product is badged ``K`` on the site), so we derive transparently
from ``keys`` and log anything that does not map, rather than inventing a code.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# SHL test-type taxonomy: full category name -> single-letter code.
CATEGORY_TO_CODE: dict[str, str] = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

# Canonical shape of an Individual Test Solution detail URL.
# Slug charset allows percent-encoding (e.g. "...-%28ssas%29-%28new%29"), which
# SHL uses for parentheses in some product URLs.
_URL_RE = re.compile(
    r"^https://www\.shl\.com/products/product-catalog/view/[A-Za-z0-9._%-]+/$"
)
_SLUG_RE = re.compile(r"/view/([A-Za-z0-9._%-]+)/?$")
_INT_RE = re.compile(r"\d+")

# Textual duration values that carry no numeric length.
_NON_NUMERIC_DURATIONS = {"variable", "untimed", ""}


def collapse_whitespace(value: Optional[str]) -> str:
    """Trim and collapse internal runs of whitespace to single spaces.

    Also normalizes the ``\\r\\n`` sequences present in scraped descriptions so
    downstream text is clean for display and embedding.
    """

    if not value:
        return ""
    return re.sub(r"\s+", " ", value.replace("\r", " ").replace("\n", " ")).strip()


def normalize_bool(value: object) -> bool:
    """Coerce SHL's ``"yes"``/``"no"`` (and common variants) to a real bool.

    Unknown/empty values are treated as ``False`` so a missing flag never
    silently reads as "supported".
    """

    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"yes", "true", "1", "y"}


def clean_str_list(items: Optional[List[str]]) -> List[str]:
    """Strip, drop empties, and de-duplicate a list while preserving order."""

    if not items:
        return []
    seen: set[str] = set()
    out: List[str] = []
    for item in items:
        cleaned = collapse_whitespace(item)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def parse_duration(duration: str, duration_raw: str = "") -> Tuple[Optional[int], str]:
    """Return ``(minutes, label)`` for a duration.

    ``minutes`` is an int when a numeric length is present, else ``None`` (for
    "Variable"/"Untimed"/empty). ``label`` is a clean human-readable string,
    falling back to the ``_raw`` field only when the primary field is empty.
    """

    primary = collapse_whitespace(duration)
    if not primary:
        # Fall back to e.g. "Approximate Completion Time in minutes = max 30".
        raw = collapse_whitespace(duration_raw)
        match = _INT_RE.search(raw)
        if match:
            minutes = int(match.group())
            return minutes, f"{minutes} minutes"
        return None, ""

    if primary.lower() in _NON_NUMERIC_DURATIONS:
        return None, primary  # e.g. "Variable"

    match = _INT_RE.search(primary)
    minutes = int(match.group()) if match else None
    return minutes, primary


def keys_to_test_type(keys: List[str]) -> Tuple[List[str], List[str]]:
    """Map category ``keys`` to test-type codes, preserving order.

    Returns ``(codes, unmapped)`` where ``unmapped`` lists any category with no
    known code so the caller can log it instead of silently dropping signal.
    """

    codes: List[str] = []
    unmapped: List[str] = []
    for key in keys:
        cleaned = collapse_whitespace(key)
        code = CATEGORY_TO_CODE.get(cleaned)
        if code is None:
            unmapped.append(cleaned)
        elif code not in codes:
            codes.append(code)
    return codes, unmapped


def normalize_url(url: str) -> Optional[str]:
    """Return a canonical Individual-Test-Solution URL, or ``None`` if invalid.

    Upgrades ``http``→``https``, ensures a single trailing slash, and validates
    the path shape. Anything that is not a catalog ``view`` URL is rejected so
    the API can never emit an off-catalog link.
    """

    if not url:
        return None
    candidate = url.strip()
    if candidate.startswith("http://"):
        candidate = "https://" + candidate[len("http://") :]
    if not candidate.endswith("/"):
        candidate += "/"
    return candidate if _URL_RE.match(candidate) else None


def slug_from_url(url: str) -> str:
    """Extract the product slug (the stable per-product identifier) from a URL."""

    match = _SLUG_RE.search(url or "")
    return match.group(1) if match else ""

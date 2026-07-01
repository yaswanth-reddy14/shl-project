"""Reference live scraper for the SHL product catalog (FALLBACK / DOCUMENTATION).

Why this is a fallback and not the primary data path
----------------------------------------------------
As of 2026 the SHL catalog at
``https://www.shl.com/solutions/products/product-catalog/`` is a
JavaScript-rendered single-page app. Verified behavior:

* Every catalog path returns an identical ~346 KB hydration *shell*; the
  product table is not in the server HTML.
* The listing is built client-side from hash-named webpack chunks, so there is
  no stable, documented HTML table or JSON endpoint to parse with requests.

A pure ``requests`` + ``BeautifulSoup`` scraper therefore cannot extract the
catalogue — it would only ever see the empty shell. The project's primary data
path is instead ``scraper/ingest.py``, which ingests the provided catalogue
JSON (the assignment supplies the catalogue directly).

This module documents how a live scrape *would* be structured if SHL served the
legacy server-rendered table again (or via a headless browser that produces the
same DOM). It fetches with retries and parses the historical table layout. It is
intentionally not wired into the build; it exists so the scraping design is
inspectable and defensible.
"""

from __future__ import annotations

import logging
import time
from typing import Iterable, List, Optional

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

CATALOG_URL = "https://www.shl.com/solutions/products/product-catalog/"
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}
PAGE_SIZE = 12  # SHL's historical pagination stride.


def fetch(url: str, *, retries: int = 3, backoff: float = 1.5, timeout: int = 20) -> Optional[str]:
    """GET a URL with exponential backoff. Returns HTML or ``None`` on failure."""

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers=_HEADERS, timeout=timeout)
            response.raise_for_status()
            return response.text
        except requests.RequestException as exc:
            wait = backoff ** attempt
            logger.warning("Fetch failed (%d/%d) for %s: %s", attempt, retries, url, exc)
            if attempt < retries:
                time.sleep(wait)
    logger.error("Giving up on %s after %d attempts", url, retries)
    return None


def parse_listing_rows(html: str) -> List[dict]:
    """Parse the legacy Individual-Test-Solutions table into row dicts.

    Extracts name, URL, and the remote/adaptive/test-type badges from the
    historical ``.custom__table-responsive`` layout. Returns ``[]`` when the
    table is absent (the current SPA case), which the caller can detect.
    """

    soup = BeautifulSoup(html, "lxml")
    rows: List[dict] = []
    for table in soup.select("div.custom__table-responsive table"):
        heading = table.find_previous(["h2", "h3", "h4"])
        if heading and "individual test solutions" not in heading.get_text(strip=True).lower():
            continue  # skip the Pre-packaged Job Solutions table
        for tr in table.select("tbody tr"):
            link = tr.find("a", href=True)
            if not link:
                continue
            badges = tr.select("span.catalogue__circle.-yes")
            rows.append(
                {
                    "name": link.get_text(strip=True),
                    "link": requests.compat.urljoin(CATALOG_URL, link["href"]),
                    "remote": "yes" if len(badges) >= 1 else "no",
                    "adaptive": "yes" if len(badges) >= 2 else "no",
                    "keys": [k.get_text(strip=True) for k in tr.select("span.product-catalogue__key")],
                }
            )
    return rows


def iter_catalog_pages(max_pages: int = 60) -> Iterable[str]:
    """Yield HTML for each catalog page until an empty/again-shell page is hit."""

    for page in range(max_pages):
        url = f"{CATALOG_URL}?start={page * PAGE_SIZE}&type=1"
        html = fetch(url)
        if not html or not parse_listing_rows(html):
            logger.info("No parseable rows at page %d; stopping.", page)
            return
        yield html


def scrape() -> List[dict]:
    """Best-effort live scrape. Returns [] against the current SPA (by design)."""

    listing: List[dict] = []
    for html in iter_catalog_pages():
        listing.extend(parse_listing_rows(html))
    if not listing:
        logger.error(
            "Live scrape returned 0 rows — the SHL catalog is a JS SPA. "
            "Use scraper/ingest.py with the provided catalogue instead."
        )
    return listing


if __name__ == "__main__":  # pragma: no cover - manual diagnostic only
    logging.basicConfig(level=logging.INFO)
    print(f"Scraped {len(scrape())} rows")

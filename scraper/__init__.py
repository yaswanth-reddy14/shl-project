"""Build-time catalog ingestion tooling.

This package turns the provided SHL catalogue (raw JSON) into a clean,
validated, normalized ``catalog.json`` that the FastAPI service consumes at
runtime. It is a *build step*, not part of the deployed service — the API only
ever reads the generated JSON, never these modules.
"""

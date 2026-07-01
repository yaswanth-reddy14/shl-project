"""Build-time retrieval preparation and (later) vector index tooling.

Phase 3 turns ``scraper/catalog.json`` into ``retrieval_documents.json``: one
embedding-ready ``retrieval_text`` per assessment plus preserved structured
``metadata`` for filtering. Like ``scraper/``, this is build tooling — the
deployed service consumes the generated JSON, not these modules.
"""

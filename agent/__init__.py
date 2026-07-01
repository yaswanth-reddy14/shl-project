"""Deterministic agent reasoning layer.

This package decides — without any LLM — when the agent should clarify,
retrieve, refine, compare, or refuse, and plans multi-aspect hybrid retrieval to
maximize Recall@10. Phase 6 wraps these deterministic decisions with natural
language generation and the FastAPI endpoint; nothing here calls an LLM.
"""

"""LLM grounding + generation layer.

This package is a thin, safety-focused shell around Gemini. All business logic
lives in the deterministic ``agent`` package; here Gemini only turns a grounded,
pre-decided context into natural language. Gemini never sees the raw catalogue,
never chooses assessments, and never supplies URLs — the grounding layer feeds
it only retrieved documents, and the response builder attaches the structured
recommendations from those same documents.
"""

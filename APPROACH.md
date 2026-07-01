# SHL Conversational Assessment Recommender — Approach

## Architecture

A **deterministic reasoning core** decides every action; the **LLM only phrases
the reply**. This inversion is the central design choice: it makes behavior
testable, reproducible, and hallucination-proof for the parts that matter
(which assessments, which URLs).

```
FastAPI → ResponseOrchestrator → AgentRouter (no LLM) → GroundedResponder (Gemini) 
```

* **FastAPI (`app/`)** — thin adapter: validate request → call orchestrator →
  serialize. No business logic.
* **ResponseOrchestrator** — sequences the pipeline and owns all failure
  handling; every degraded path returns a schema-valid response.
* **AgentRouter (`agent/`)** — the brain: analysis, intent, constraints,
  clarify/refine/compare/refuse engines, and the retrieval planner. No LLM.
* **GroundedResponder (`llm/`)** — grounding + Gemini generation, phrasing only.

Stack: **FastAPI + Uvicorn**, **Sentence-Transformers (all-MiniLM-L6-v2)** +
**FAISS** for semantic search, an in-house **BM25** for lexical search,
**Gemini 2.5 Flash** for NLG, **Pydantic** for the contract. Chosen for a small,
fast, free-tier-friendly footprint with exact, inspectable retrieval.

## Agent design

The router runs ordered, deterministic rules — **refuse → compare → refine →
clarify → recommend**:

* **Clarify** when signal is thin (no role/skill, or a lone skill with no
  seniority), asking at most one or two questions to respect the 8-turn cap. A
  vague turn-1 never yields a recommendation.
* **Recommend** 1–10 items once constraints suffice.
* **Refine** treats "add personality / drop REST / drop the OPQ" as *deltas* on
  accumulated constraints — never a restart — including named-product exclusion.
* **Compare** resolves named assessments (with abbreviations like OPQ→OPQ32r) to
  catalogue documents and returns a structured request.
* **Refuse** legal/medical/political/general-HR/off-topic/injection with
  conservative patterns that avoid false-positives on legit catalogue queries.

Because the API is stateless, the `ConversationAnalyzer` rebuilds all context
(accumulated constraints, prior questions, previous recommendations, refinement
history) from the full message history every turn.

## Context engineering

The catalogue is translated into retrieval-ready documents (`vectorstore/
build_documents.py`): a structured, labelled `retrieval_text` block per
assessment plus **grounded keyword expansion** and **search aliases** generated
by deterministic rules that fire *only* when their trigger appears in that
assessment's own text (a Java test never gets "leadership" keywords). This
bridges the manager's vocabulary ("Java backend dev") and the catalogue's
wording ("Core Java (Advanced Level)") without inventing facts.

Prompts hand Gemini only a `PromptContext` — the retrieved subset, never the
full catalogue — with hard rules: use only supplied items, never write names or
URLs, say when data is missing, stay in scope.

## Retrieval strategy

The largest lever on Recall@10 is **multi-aspect hybrid retrieval**. Instead of
embedding one giant query, the planner decomposes constraints into independent
aspects (each language, framework, DB, cloud, skill, role, and requested
assessment type), retrieves each with **semantic (FAISS) + BM25** fusion
(0.6/0.4), then merges by summed normalized similarity with deterministic rerank
boosts (assessment-type match, seniority↔job-level, multi-aspect coverage,
keyword/alias overlap). For a genuine role hire it also adds low-weight default
"personality" and "cognitive" aspects, mirroring SHL practice (OPQ32r / Verify
G+ appear in most expected shortlists).

## Grounding & hallucination prevention (layered)

1. **Structural** — recommendations (name/url/test_type) come only from
   retrieved documents, never parsed from model output. An adversarial LLM that
   emitted a fake assessment produced zero fake recommendations.
2. **URL scrub** — any URL in Gemini's prose is stripped; real URLs travel only
   in the structured list.
3. **Prompt constraints** — system + per-intent rules forbid invention.
4. **Fallback** — if Gemini is unavailable, a deterministic grounded reply keeps
   the service schema-correct.

## Evaluation

Two harnesses, both parsing the 10 public traces dynamically (no hardcoding):

* **Retrieval** (`vectorstore/evaluate_retrieval.py`) compares strategies —
  single-query **0.411** → multi-aspect **0.396** → **hybrid 0.528** mean
  Recall@10 — and writes a per-trace failure report.
* **End-to-end replay** (`tests/replay_eval.py`) runs the full stateless
  pipeline multi-turn: **Recall@10 = 0.528, 0 schema failures, 0 hallucinated
  URLs, 3/3 behavior probes.**

14 pytest integration tests cover the five behaviors, input validation, and
LLM-unavailable degradation. Live latency ≈ 6–7 s/request (Gemini-bound), well
under the 30 s cap; retrieval ≈ 0.1 s.

**What didn't work:** Reciprocal-rank fusion *lowered* recall (0.494 vs 0.528),
so it was measured and discarded in favour of normalized-score-sum — a decision
made from data, not intuition.

## Trade-offs

* **Deterministic reasoning over LLM agency** — less "magical" flexibility, but
  reproducible, debuggable, and cheap; the LLM can't derail the shortlist.
* **Exact FAISS (`IndexFlatIP`)** — no ANN recall loss at 377 items; trivially
  fast. Would swap for IVF/HNSW only at much larger scale.
* **In-house BM25** — one fewer dependency, fully transparent ranking.
* **Provided catalogue over live scraping** — the live SHL site is now a JS SPA
  a static scraper can't read; ingesting the supplied catalogue is robust and is
  the assignment's intent.

## Known limitations

* Report/output variants (e.g. "OPQ Leadership Report") and default add-ons are
  the main recall misses — role queries surface the parent instrument but not
  every variant (see the failure report).
* Constraint vocabularies are curated to the catalogue domain, not exhaustive.
* Comparison target resolution is heuristic (name/alias/abbreviation).

## Future improvements

* Link instrument → report/variant families and co-retrieve them.
* A light cross-encoder re-ranker on the merged candidate pool.
* Expand grounded aliases from catalogue co-occurrence statistics.
* Cache Gemini responses per (constraints, intent) to cut latency further.

## AI tooling

AI-assisted coding (Claude) was used for implementation scaffolding and
docstrings under a strict phase-by-phase, review-before-proceed process; all
design decisions, retrieval strategy, and evaluation were directed and verified
manually.

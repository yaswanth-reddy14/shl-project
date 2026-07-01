# SHL Conversational Assessment Recommender

A stateless, conversational agent that guides a hiring manager from a vague
intent ("I'm hiring a Java developer") to a grounded shortlist of SHL
assessments. Built for the SHL AI Intern take-home assignment.

The agent **clarifies** vague queries, **recommends** 1–10 catalogue
assessments, **refines** shortlists on the fly, **compares** assessments from
catalogue data, and **refuses** off-topic / legal / injection requests — all
grounded strictly in the scraped SHL catalogue. A deterministic reasoning layer
makes every decision; Gemini only phrases the reply.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Readiness probe → `{"status": "ok"}` (HTTP 200). |
| `POST` | `/chat` | Stateless multi-turn chat (full history in every request). |

**`POST /chat` request**
```json
{ "messages": [ { "role": "user", "content": "Hiring a Java developer" } ] }
```
**Response**
```json
{
  "reply": "…",
  "recommendations": [ { "name": "…", "url": "https://www.shl.com/…", "test_type": "K" } ],
  "end_of_conversation": false
}
```
`recommendations` is empty while clarifying, comparing, or refusing; it holds
1–10 items once the agent commits to a shortlist.

## Architecture

```
FastAPI (app/)  ── thin adapter: validate → orchestrate → serialize
   └─ ResponseOrchestrator (app/response_orchestrator.py)  ── sequencing + resilience
        ├─ AgentRouter (agent/)         ── deterministic brain (NO LLM)
        │    ConversationAnalyzer · IntentDetector · ConstraintExtractor
        │    ClarificationEngine · RefinementEngine · ComparisonEngine
        │    RefusalEngine · MultiAspectPlanner (hybrid retrieval)
        │       └─ Retriever (FAISS) + BM25Index  (vectorstore/)
        └─ GroundedResponder (llm/)      ── grounding + Gemini phrasing only
             GroundingLayer · prompts · GeminiClient · ResponseBuilder
```
Data pipeline (build-time): `scraper/` (catalogue → `catalog.json`) →
`vectorstore/build_documents.py` (retrieval docs) → `vectorstore/embed.py`
(FAISS index + embeddings + metadata).

## Project layout
```
app/          FastAPI app, schemas, config, DI, ResponseOrchestrator
agent/        deterministic reasoning layer (11 modules)
llm/          grounding layer + Gemini client + prompts + response builder
vectorstore/  retrieval docs, embeddings, FAISS index, retriever, BM25, evaluation
scraper/      catalogue ingestion pipeline + catalog.json (source of truth)
tests/        integration tests + end-to-end replay evaluation
data/sample_conversations/   the 10 public traces (dev/eval only)
Dockerfile · render.yaml · requirements.txt · APPROACH.md
```

## Local setup

Requires **Python 3.11**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then put your real GEMINI_API_KEY in .env (never commit it)
```

Run the service:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health                       # {"status":"ok"}
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"Hiring a Java developer"}]}'
```
Interactive docs at `http://localhost:8000/docs`.

> Without a `GEMINI_API_KEY` the service still runs and returns schema-valid
> responses via a deterministic grounded fallback (recommendations are
> unaffected — they never depend on the LLM).

## Rebuilding the data artifacts (optional)

The committed `vectorstore/` artifacts are ready to use. To rebuild from the raw
catalogue:
```bash
python -m scraper.ingest             # scraper/raw_catalog.json → catalog.json (+ summary)
python -m vectorstore.build_documents # → retrieval_documents.json
python -m vectorstore.embed          # → faiss.index, embeddings.npy, metadata.pkl
```

## Tests & evaluation
```bash
pytest tests/ -q                         # 14 integration + replay tests
python -m tests.replay_eval              # end-to-end Recall@10 + behavior report
python -m vectorstore.evaluate_retrieval # retrieval-layer strategy comparison + failure report
```

## Deployment (Render, Docker)

The `Dockerfile` bakes the embedding model into the image (fast cold start) and
ships the pre-built FAISS index; only `GEMINI_API_KEY` is needed at runtime.

**Render (Blueprint):**
1. Push this repo to GitHub.
2. Render → **New + → Blueprint** → select the repo (`render.yaml` is detected).
3. Set **`GEMINI_API_KEY`** in the dashboard (Environment).
4. Deploy. Render builds the image, runs `uvicorn`, and health-checks `/health`.

**Docker (any host):**
```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_key shl-recommender
```

### Environment variables
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GEMINI_API_KEY` | for live LLM replies | — | Google Gemini API key. |
| `GEMINI_MODEL` | no | `gemini-2.5-flash` | Generation model. |
| `LOG_LEVEL` | no | `INFO` | Log verbosity. |
| `PORT` | injected by host | `8000` | Server port. |

> **Secrets:** keep real keys in `.env` (gitignored) or the host's secret store.
> `.env.example` should hold a placeholder, not a live key.

See [APPROACH.md](APPROACH.md) for design rationale, retrieval strategy, and
evaluation.

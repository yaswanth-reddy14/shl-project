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
| `GET` | `/` | Opens interactive API documentation. |
| `GET` | `/health` | Returns HTTP 200 after retrieval loads or HTTP 503 when retrieval is unavailable. |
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
Dockerfile · render.yaml · requirements.txt · requirements-runtime.txt · APPROACH.md
```

## Local setup

Requires **Python 3.11**.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade "pip>=26.2" "setuptools>=84.1.0"
# Linux/Windows CPU build. On macOS, skip this line.
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.14.1"
pip install -r requirements.txt
cp .env.example .env      # optionally set GEMINI_API_KEY in this ignored file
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
pytest tests/ -q
python -m tests.replay_eval              # end-to-end Recall@10 + behavior report
python -m vectorstore.evaluate_retrieval # retrieval-layer strategy comparison + failure report
```

The encoder regression runs when `SHL_ONNX_MODEL_DIR` points to the packaged
tokenizer and model. It compares normalized vectors with the committed
reference vectors.

## Deployment (Render, Docker)

The Docker image uses the full-precision ONNX export of the same MiniLM
checkpoint used to generate the shipped FAISS index. The tokenizer and model
are installed during the image build, so runtime retrieval works offline. The
local index-building and evaluation tools continue to use Sentence Transformers. Set
`GEMINI_API_KEY` to enable optional model-generated wording. The app serves its
interactive API documentation directly and has no separate frontend or database.

**Render (Blueprint):**
1. Push this repo to GitHub.
2. Render → **New + → Blueprint** → select the repo (`render.yaml` is detected).
3. If you use Gemini, set **`GEMINI_API_KEY`** in the dashboard (Environment).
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
| `GEMINI_MODEL` | no | `gemini-3.5-flash-lite` | Generation model. |
| `LOG_LEVEL` | no | `INFO` | Log verbosity. |
| `RETRIEVAL_TOP_K` | no | `10` | Number of search candidates requested by the orchestrator. |
| `PORT` | injected by host | `8000` | Server port. |

> **Secrets:** keep real keys in `.env` (gitignored) or the host's secret store.
> `.env.example` should hold a placeholder, not a live key.

If `/health` returns 503, check the startup logs for a missing model, catalogue,
or FAISS artifact. A local setup downloads the embedding model on its first run.
The existing non-Gemini fallback handles temporary generation failures.

See [APPROACH.md](APPROACH.md) for design rationale, retrieval strategy, and
evaluation.

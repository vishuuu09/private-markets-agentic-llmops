# Private Markets Agentic AI & LLMOps Platform

A learning and engineering project for building an evidence-grounded research assistant for private-markets documents. The project is designed to grow in phases toward agent orchestration, retrieval, benchmarking, governance, ModelOps, observability, caching, model routing, and adaptation.

> **Status:** Phase 1 foundation only. The scaffold is runnable and includes a basic document search endpoint, health endpoint, tests, and configuration. The roadmap describes planned features; do not claim them as implemented until each phase is built and tested.

## Phase 1 implemented
- FastAPI application with `/health` and `/documents/search`.
- Local text/Markdown document loader (sample documents included).
- TF-IDF retrieval baseline with source metadata and scores.
- Pydantic request/response schemas.
- Configurable settings through environment variables.
- Unit tests for retrieval and API endpoints.
- Dockerfile and Compose setup.

## Roadmap (planned, not yet implemented)
1. RAG: chunking, embeddings, vector store, citation-aware answer generation.
2. Agent harness: LangGraph planner/retriever/tool executor/critic/verifier, typed state, bounded iterations and budgets.
3. Tool calling: document search, SQL read-only query, calculator and approved HTTP tool interfaces.
4. Evaluation: dataset versioning, answer-quality, retrieval, groundedness, latency and cost metrics; regression and adversarial tests.
5. Benchmarking: compare multiple local/open models with a reproducible harness and quality/latency/cost/license/security record.
6. Model adaptation: documented LoRA experiment with train/validation split, baseline comparison and reproducibility.
7. ModelOps: MLflow experiments/artifacts, model versioning/registry, promotion gates and rollback demonstration.
8. Caching: retrieval/response cache, explicit cache keys, freshness and invalidation tests.
9. Observability: structured logs, traces, token/latency/error metrics; Prometheus/Grafana dashboards.
10. Drift & monitoring: scheduled evaluation and alert on metric changes; human feedback workflow.
11. Security & governance: RBAC, document access controls, audit trail, provenance, prompt-injection checks, human approval for consequential actions.
12. Deployment hardening: CI, lint/type checks, integration tests, container health checks and deployment documentation.

## Quick start (Windows PowerShell)

```powershell
cd private_markets_agentic_llmops
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
uvicorn app.main:app --reload
```

Open API docs: http://127.0.0.1:8000/docs

Search the included sample documents:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/documents/search -ContentType 'application/json' -Body '{"query":"fund strategy and risk","top_k":3}'
```

## Run tests

```powershell
pytest -q
```

## Docker

```powershell
docker compose up --build
```

## Project structure

```text
app/
  api/       API route modules
  core/      configuration
  services/  ingestion and baseline retrieval
  agents/    future agent orchestration
  evaluation/ future benchmark/evaluation modules
data/sample_docs/  fictional sample research documents
 tests/      tests
 docs/       architecture and roadmap notes
```

## Data disclaimer
Sample documents are fictional and for development/testing only. Do not use the output for investment decisions. The initial retrieval baseline is lexical TF-IDF and does not generate answers or establish factual accuracy.

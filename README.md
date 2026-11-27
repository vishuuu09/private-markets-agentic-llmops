# Private Markets Agentic AI & LLMOps Platform

An agentic AI and Retrieval-Augmented Generation (RAG) platform designed to transform private-markets documents into structured, evidence-backed research insights. The system combines semantic retrieval, multi-agent orchestration, claim-level verification, and evaluation workflows to support more reliable financial research.

**GitHub:** https://github.com/vishuuu09/private-markets-agentic-llmops

---

## Overview

Private-markets research involves analysing large volumes of investment documents, financial reports, risk assessments, valuation summaries, and portfolio updates.

This project addresses that challenge through an AI-powered research platform that retrieves relevant evidence, decomposes complex questions, generates contextual answers, and verifies individual claims against retrieved sources.

The platform uses a multi-agent architecture to coordinate research, analysis, and verification while maintaining source traceability.

## Key Features

- **Document Intelligence:** Load, process, and chunk private-markets documents while preserving useful document context.
- **Hybrid Retrieval:** Support TF-IDF and semantic retrieval approaches for finding relevant information.
- **Semantic Chunk Retrieval:** Retrieve relevant document sections using chunk-level semantic similarity.
- **Query Decomposition:** Break complex research questions into smaller, focused retrieval queries.
- **Retrieval-Augmented Generation:** Generate answers grounded in retrieved document evidence.
- **Agentic Research Workflow:** Coordinate Planner, Researcher, Analyst, and Verifier agents using LangGraph.
- **Evidence Attribution:** Associate generated answers with source references for traceability.
- **Claim-Level Verification:** Evaluate individual answer claims as SUPPORTED, UNSUPPORTED, or UNCERTAIN.
- **Retrieval Evaluation:** Benchmark retrieval strategies using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).
- **REST API:** Expose document search, RAG, agentic research, and health-check functionality through FastAPI.
- **Containerization:** Support container-based execution using Docker.

## System Architecture

```text
                 User Research Question
                          |
                          v
                 FastAPI Application
                          |
                          v
                  Query Decomposition
                          |
                          v
                  Retrieval Engine
                  /              \
                 v                v
          TF-IDF Search      Semantic Search
                 \                /
                  v              v
                 Relevant Evidence
                          |
                          v
                 LangGraph Workflow
                          |
             +------------+------------+
             |            |            |
             v            v            v
          Planner     Researcher    Analyst
             |            |            |
             +------------+------------+
                          |
                          v
                   Evidence Verifier
                          |
                          v
              Grounded Research Response
                          |
                          v
                  Source References
```

## Agent Workflow

The platform uses a LangGraph-based workflow with four specialised agents:

| Agent | Responsibility |
|---|---|
| Planner | Understands the research question and determines the research approach. |
| Researcher | Retrieves relevant information from the document collection. |
| Analyst | Synthesises retrieved evidence into a contextual response. |
| Verifier | Evaluates answer claims against available evidence and identifies uncertainty. |

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | FastAPI |
| Agent Orchestration | LangGraph |
| LLM Integration | Ollama, Llama 3.2 |
| Retrieval | TF-IDF, Semantic Retrieval |
| RAG | Retrieval-Augmented Generation |
| Data Processing | Document Loading, Text Chunking |
| Evaluation | Precision@K, Recall@K, MRR |
| Testing | Pytest |
| Deployment | Docker, Docker Compose |
| API Documentation | Swagger / OpenAPI |

## Retrieval Evaluation

The platform includes a benchmark dataset of 15 manually labelled research queries to compare retrieval strategies.

| Retrieval Strategy | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| TF-IDF | 0.378 | 1.000 | 0.889 |
| Semantic Retrieval | 0.378 | 1.000 | 0.889 |
| Chunk Semantic Retrieval | 0.356 | 0.967 | 0.922 |

These results provide a baseline comparison on the project's sample dataset. They are not a claim of performance on external or production private-markets data.

## Project Structure

```text
private-markets-agentic-llmops/
│
├── app/
│   ├── agents/
│   │   ├── state.py
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   └── workflow.py
│   │
│   ├── api/
│   │   └── routes.py
│   │
│   ├── core/
│   │   └── config.py
│   │
│   ├── evaluation/
│   │   └── retrieval_evaluator.py
│   │
│   └── services/
│       ├── document_loader.py
│       ├── retriever.py
│       ├── semantic_retriever.py
│       ├── chunk_semantic_retriever.py
│       ├── chunker.py
│       ├── query_decomposer.py
│       ├── rag_service.py
│       ├── evidence_verifier.py
│       └── llm_client.py
│
├── data/
│   ├── sample_docs/
│   └── evaluation/
│       └── retrieval_queries.json
│
├── docs/
│   ├── architecture.md
│   └── skills_evidence_matrix.md
│
├── tests/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12+
- Git
- Ollama
- Docker (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/vishuuu09/private-markets-agentic-llmops.git
cd private-markets-agentic-llmops
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the LLM

Install and start Ollama, then pull the configured model:

```bash
ollama pull llama3.2
```

Ensure the Ollama service is running and configure the application using the provided `.env.example` file.

### 5. Run the Application

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Open the API documentation:

```text
http://127.0.0.1:8001/docs
```

### 6. Run Tests

```bash
python -m pytest -v
```

### 7. Run with Docker

```bash
docker compose up --build
```

## API Capabilities

The FastAPI application provides endpoints for:

- Application health checks.
- Document ingestion and processing.
- Document search using supported retrieval strategies.
- Retrieval-augmented question answering.
- Agentic research workflows.

Interactive endpoint documentation is available through Swagger UI at `/docs`.

## Responsible AI and Reliability

The platform is designed around evidence traceability and uncertainty awareness.

Key considerations include:

- Source references for retrieved evidence.
- Claim-level answer verification.
- Explicit handling of unsupported or uncertain claims.
- Separation of retrieval, reasoning, and verification stages.
- Evaluation of retrieval quality using labelled queries.

An LLM-based verifier is not a guarantee of factual correctness. Its outputs should be reviewed against the underlying source documents, particularly for high-impact financial decisions.

## Current Scope and Limitations

This project is a research and engineering prototype built around fictional private-markets sample documents.

It demonstrates document retrieval, agent orchestration, RAG, evidence verification, API development, and retrieval evaluation. It should not be treated as a production investment decision system or as a substitute for professional financial due diligence.

## Future Enhancements

- Model registry and version-controlled model releases.
- LLM evaluation and regression-testing pipelines.
- Retrieval and generation observability.
- Agent execution tracing and replay.
- Human-in-the-loop approval for high-impact outputs.
- Access control and document-level permissions.
- Production deployment and monitoring.
- Expanded evaluation datasets using domain-specific financial documents.

## Author

**Sai Vishal Mittapalli**

- LinkedIn: https://www.linkedin.com/in/sai-vishal-mittapalli-206676357/
- GitHub: https://github.com/vishuuu09

---

*Built to explore the engineering of grounded, traceable, and evaluation-driven agentic AI systems for private-markets research.*

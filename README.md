# Private Markets Agentic AI & LLMOps Platform

An AI-powered research platform that transforms unstructured private-markets documents into structured, evidence-backed insights using Retrieval-Augmented Generation (RAG), multi-agent orchestration, and LLM-based verification.

**Project Status:** In Progress

## Overview

Private-markets research requires analyzing large volumes of documents, identifying relevant information, and validating findings against reliable evidence.

This project explores an agentic AI architecture that automates key stages of this workflow, from document ingestion and semantic retrieval to research synthesis and claim-level evidence verification.

The platform uses locally hosted language models and a modular architecture to support experimentation, evaluation, and development.

## Key Features

- **Document Processing:** Document loading, text extraction, and chunking.
- **Hybrid Retrieval Approaches:** TF-IDF, semantic retrieval, and chunk-level semantic retrieval.
- **RAG Pipeline:** Context-aware response generation using retrieved document evidence.
- **Multi-Agent Orchestration:** Research workflow coordinated using LangGraph.
- **Evidence Verification:** LLM-based claim verification with SUPPORTED, UNSUPPORTED, and UNCERTAIN verdicts.
- **Retrieval Evaluation:** Benchmarking using a manually labelled dataset.
- **REST API:** FastAPI endpoints for retrieval, RAG, and agentic research.
- **Local LLM Inference:** Integration with Ollama for locally hosted language models.

## System Architecture

```text
             Private Markets Documents
                       |
                       v
                Document Loader
                       |
                       v
                  Text Chunker
                       |
                       v
                Retrieval Engine
               /       |        \
          TF-IDF   Semantic   Chunk Semantic
               \       |        /
                       |
                       v
                  RAG Service
                       |
                       v
              LangGraph Workflow
                       |
          +------------+------------+
          |            |            |
        Planner     Researcher    Analyst
                                    |
                                    v
                             Evidence Verifier
                                    |
                                    v
                         Verification Results
                                    |
                       +------------+------------+
                       |                         |
                    Supported              Review Required
```

## Agentic Workflow

The research workflow consists of four specialized stages:

| Agent | Responsibility |
|---|---|
| Planner | Understands the research question and creates a structured research plan. |
| Researcher | Retrieves relevant information from the document collection. |
| Analyst | Synthesizes retrieved evidence into structured research findings. |
| Verifier | Evaluates individual claims against their assigned evidence. |

The workflow uses LangGraph to coordinate the agents and maintain shared research state.

Unsupported or uncertain findings are flagged for human review rather than automatically treated as verified information.

## Retrieval Approaches

Three retrieval strategies are implemented and evaluated:

### 1. TF-IDF Retrieval

- Uses term-frequency and inverse-document-frequency representations.
- Retrieves documents based on keyword relevance.

### 2. Semantic Retrieval

- Uses Sentence Transformers embeddings.
- Identifies semantically similar documents beyond exact keyword matches.

### 3. Chunk Semantic Retrieval

- Splits documents into smaller text segments.
- Retrieves relevant chunks using embedding similarity.
- Provides more granular evidence for downstream research.

## Retrieval Evaluation

A manually labelled benchmark containing 15 research queries is used to evaluate retrieval performance.

| Retrieval Method | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|
| TF-IDF | 0.378 | 1.000 | 0.889 |
| Semantic Retrieval | 0.378 | 1.000 | 0.889 |
| Chunk Semantic Retrieval | 0.356 | 0.967 | 0.922 |

### Evaluation Observations

- Chunk Semantic Retrieval achieved the highest Mean Reciprocal Rank (MRR).
- TF-IDF and Semantic Retrieval achieved full Recall@3 on this benchmark.
- Chunk-level retrieval provides more granular evidence retrieval.
- The evaluation dataset is relatively small, so results are preliminary and require validation on a larger dataset.

## Evidence Verification

The evidence verification module evaluates generated research claims against their associated evidence.

Supported verdicts:

| Verdict | Meaning |
|---|---|
| SUPPORTED | The assigned evidence supports the claim. |
| UNSUPPORTED | The assigned evidence does not support the claim. |
| UNCERTAIN | The available evidence is insufficient or verification is inconclusive. |

The verification layer also handles invalid or incomplete responses conservatively.

Verification results are LLM-generated assessments and should not be considered a guarantee of factual correctness.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| API Framework | FastAPI, Uvicorn |
| Agent Orchestration | LangGraph, LangChain |
| Retrieval | TF-IDF, Sentence Transformers |
| LLM Runtime | Ollama |
| Language Model | Llama 3.2 |
| Data Validation | Pydantic |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |

## Project Structure

```text
private_markets_agentic_llmops/
│
├── app/
│   ├── agents/
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── analyst.py
│   │   ├── state.py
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
│       ├── chunker.py
│       ├── retriever.py
│       ├── semantic_retriever.py
│       ├── chunk_semantic_retriever.py
│       ├── llm_client.py
│       ├── rag_service.py
│       └── evidence_verifier.py
│
├── data/
│   ├── sample_docs/
│   └── evaluation/
│
├── docs/
│   ├── architecture.md
│   └── skills_evidence_matrix.md
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── pyproject.toml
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

Windows PowerShell:

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

### 4. Set Up Ollama

Install Ollama and download the local model:

```powershell
ollama pull llama3.2:3b
```

Ensure the Ollama service is running before making LLM requests.

### 5. Start the FastAPI Server

```powershell
python -m uvicorn app.main:app --reload --port 8001
```

### 6. Access API Documentation

Open:

http://localhost:8001/docs

## Running Tests

Execute the test suite using:

```powershell
python -m pytest -v
```

## Future Improvements

- Improve semantic relevance validation between claims and supporting evidence.
- Expand the retrieval evaluation dataset.
- Introduce a more complete human-review and approval workflow.
- Improve evidence-gap detection and research synthesis.
- Integrate LLM evaluation and observability.
- Explore scalable model serving and cloud deployment.


---

## Author

**Sai Vishal Mittapalli**

- GitHub: [@vishuuu09](https://github.com/vishuuu09)
- LinkedIn: [Sai Vishal](https://www.linkedin.com/in/sai-vishal-mittapalli-206676357/)

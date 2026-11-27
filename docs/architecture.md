# Architecture (current Phase 1)

```mermaid
flowchart LR
  U[Client] --> API[FastAPI]
  API --> L[Document loader]
  L --> D[Markdown / text files]
  API --> R[TF-IDF retriever]
  R --> S[Ranked snippets + source path]
  S --> U
```

The initial system is intentionally deterministic and simple so it can serve as a baseline for later RAG/agent comparisons. The next architecture will introduce chunked retrieval, embeddings, answer generation with citations, an agent graph, and a separately measured evaluator.

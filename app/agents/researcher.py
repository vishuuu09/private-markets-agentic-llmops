
from functools import lru_cache

from app.services.document_loader import load_documents
from app.services.chunk_semantic_retriever import ChunkSemanticRetriever


@lru_cache(maxsize=1)
def get_research_retriever():
    """Create and reuse the semantic document retriever."""
    documents = load_documents("data/sample_docs")
    return ChunkSemanticRetriever(documents)


class ResearchAgent:
    """
    Retrieves evidence for planner-generated research tasks.
    Preserves document and chunk provenance.
    """

    def __init__(self, retriever=None):
        self._retriever = retriever

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = get_research_retriever()
        return self._retriever

    def research(
        self,
        tasks: list[dict],
        top_k: int = 3,
    ) -> list[dict]:

        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Research tasks cannot be empty.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")

        findings = []

        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError("Each research task must be an object.")

            description = task.get("description")
            objective = task.get("objective")

            if not isinstance(description, str) or not description.strip():
                raise ValueError("Task description cannot be empty.")

            if not isinstance(objective, str) or not objective.strip():
                raise ValueError("Task objective cannot be empty.")

            query = f"{description.strip()}. {objective.strip()}"

            chunks = self.retriever.search(
                query=query,
                top_k=top_k,
            )

            evidence = [
                {
                    "doc_id": chunk["doc_id"],
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "score": chunk["score"],
                    "snippet": chunk["snippet"],
                }
                for chunk in chunks
            ]

            findings.append({
                "task_id": task.get("task_id"),
                "query": query,
                "evidence_count": len(evidence),
                "evidence": evidence,
                "status": "EVIDENCE_FOUND" if evidence else "NO_EVIDENCE",
            })

        return findings

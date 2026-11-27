
import numpy as np

from app.services.chunk_semantic_retriever import ChunkSemanticRetriever
from app.services.document_loader import Document


class FakeEmbeddingModel:
    """Mock embedding model for deterministic retrieval tests."""

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        embeddings = {
            "Financial risks include excessive leverage and refinancing requirements.": [1.0, 0.0],
            "Financial risks also include covenant breaches and interest rate changes.": [0.9, 0.1],
            "Operational risks include supplier dependency and cybersecurity incidents.": [0.0, 1.0],
            "financial risks": [1.0, 0.0],
        }

        return np.array([embeddings[text] for text in texts])


def make_documents():
    return [
        Document(
            doc_id="risk_report",
            title="Investment Risk Report",
            text=(
                "Financial risks include excessive leverage and refinancing requirements.\n\n"
                "Financial risks also include covenant breaches and interest rate changes.\n\n"
                "Operational risks include supplier dependency and cybersecurity incidents."
            ),
            source_path="data/risk_report.md",
        )
    ]


def patch_embedding_model(monkeypatch):
    monkeypatch.setattr(
        "app.services.chunk_semantic_retriever.SentenceTransformer",
        lambda model_name: FakeEmbeddingModel(),
    )


def test_retriever_returns_multiple_chunks_from_same_document(monkeypatch):
    patch_embedding_model(monkeypatch)

    retriever = ChunkSemanticRetriever(
        documents=make_documents(),
        chunk_size=100,
        chunk_overlap=0,
    )

    results = retriever.search("financial risks", top_k=3)

    assert len(results) == 3
    assert all(item["doc_id"] == "risk_report" for item in results)

    chunk_ids = [item["chunk_id"] for item in results]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_retriever_respects_top_k(monkeypatch):
    patch_embedding_model(monkeypatch)

    retriever = ChunkSemanticRetriever(
        documents=make_documents(),
        chunk_size=100,
        chunk_overlap=0,
    )

    results = retriever.search("financial risks", top_k=2)

    assert len(results) == 2


def test_retriever_returns_empty_for_blank_query(monkeypatch):
    patch_embedding_model(monkeypatch)

    retriever = ChunkSemanticRetriever(documents=[])

    assert retriever.search("   ") == []


from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import settings
from app.services.document_loader import Document


class SemanticRetriever:
    """Semantic document retrieval using sentence embeddings."""

    def __init__(
        self,
        documents: list[Document],
        model_name: str | None = None,
    ):
        self.documents = documents
        self.model_name = model_name or settings.embedding_model

        self.model = SentenceTransformer(self.model_name)
        self.document_embeddings = None

        if documents:
            texts = [doc.text for doc in documents]
            self.document_embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        if (
            not query.strip()
            or not self.documents
            or self.document_embeddings is None
        ):
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        scores = cosine_similarity(
            query_embedding,
            self.document_embeddings,
        ).ravel()

        ranked_indices = scores.argsort()[::-1][:max(1, top_k)]

        results = []

        for idx in ranked_indices:
            doc = self.documents[int(idx)]

            results.append({
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source_path": doc.source_path,
                "score": round(float(scores[idx]), 6),
                "snippet": doc.text[:500],
            })

        return results

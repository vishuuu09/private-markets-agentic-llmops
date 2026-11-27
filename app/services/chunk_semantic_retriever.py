
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import settings
from app.services.chunker import DocumentChunk, DocumentChunker
from app.services.document_loader import Document


class ChunkSemanticRetriever:
    """Semantic retrieval over document chunks with source provenance."""

    def __init__(
        self,
        documents: list[Document],
        model_name: str | None = None,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        self.model_name = model_name or settings.embedding_model

        chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        self.chunks: list[DocumentChunk] = (
            chunker.split_documents(documents)
        )

        self.model = SentenceTransformer(self.model_name)
        self.chunk_embeddings = None

        if self.chunks:
            texts = [chunk.text for chunk in self.chunks]

            self.chunk_embeddings = self.model.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Return the most relevant chunks with document provenance."""

        if (
            not query.strip()
            or top_k <= 0
            or not self.chunks
            or self.chunk_embeddings is None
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
            self.chunk_embeddings,
        ).ravel()

        ranked_indices = scores.argsort()[::-1]

        results = []
        seen_documents = set()

        for idx in ranked_indices:
            chunk = self.chunks[int(idx)]

            # Return at most one chunk per source document.
            if chunk.doc_id in seen_documents:
                continue

            seen_documents.add(chunk.doc_id)

            results.append({
                "chunk_id": chunk.chunk_id,
                "chunk_index": chunk.chunk_index,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "source_path": chunk.source_path,
                "score": round(float(scores[idx]), 6),
                "snippet": chunk.text,
            })

            if len(results) >= top_k:
                break

        return results

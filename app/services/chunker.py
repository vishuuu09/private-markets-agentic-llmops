
from pydantic import BaseModel

from app.services.document_loader import Document


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source_path: str
    chunk_index: int


class DocumentChunker:
    """Split documents into overlapping chunks while preserving provenance."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_document(self, document: Document) -> list[DocumentChunk]:
        """Split one document into overlapping character-based chunks."""

        text = document.text.strip()

        if not text:
            return []

        chunks = []
        start = 0
        chunk_index = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))

            # Prefer ending at a word boundary when possible.
            if end < len(text):
                boundary = text.rfind(" ", start, end)

                if boundary > start:
                    end = boundary

            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{document.doc_id}_chunk_{chunk_index}",
                        doc_id=document.doc_id,
                        title=document.title,
                        text=chunk_text,
                        source_path=document.source_path,
                        chunk_index=chunk_index,
                    )
                )

                chunk_index += 1

            if end >= len(text):
                break

            start = max(0, end - self.chunk_overlap)

        return chunks

    def split_documents(
        self,
        documents: list[Document],
    ) -> list[DocumentChunk]:
        """Split multiple documents into a single chunk collection."""

        all_chunks = []

        for document in documents:
            all_chunks.extend(self.split_document(document))

        return all_chunks

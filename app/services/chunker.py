
import re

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
    """Split documents into overlapping, paragraph-aware chunks."""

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

    def _split_long_paragraph(self, paragraph: str) -> list[str]:
        """Split oversized paragraphs at sentence and word boundaries."""

        if len(paragraph) <= self.chunk_size:
            return [paragraph]

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)

        pieces = []
        current = ""

        for sentence in sentences:
            sentence = sentence.strip()

            if not sentence:
                continue

            if len(sentence) > self.chunk_size:
                if current:
                    pieces.append(current)
                    current = ""

                words = sentence.split()
                word_chunk = ""

                for word in words:
                    # Split unusually long words without losing characters.
                    if len(word) > self.chunk_size:
                        if word_chunk:
                            pieces.append(word_chunk)
                            word_chunk = ""

                        for start in range(0, len(word), self.chunk_size):
                            pieces.append(
                                word[start:start + self.chunk_size]
                            )

                        continue

                    candidate = f"{word_chunk} {word}".strip()

                    if len(candidate) <= self.chunk_size:
                        word_chunk = candidate
                    else:
                        if word_chunk:
                            pieces.append(word_chunk)

                        word_chunk = word

                if word_chunk:
                    current = word_chunk

            else:
                candidate = f"{current} {sentence}".strip()

                if len(candidate) <= self.chunk_size:
                    current = candidate
                else:
                    if current:
                        pieces.append(current)

                    current = sentence

        if current:
            pieces.append(current)

        return pieces

    def _apply_overlap(
        self,
        text: str,
        previous_text: str,
    ) -> str:
        """Add word-safe overlap from the preceding chunk."""

        if self.chunk_overlap <= 0 or not previous_text:
            return text

        overlap = previous_text[-self.chunk_overlap:]

        # Avoid starting overlap in the middle of a word.
        first_space = overlap.find(" ")

        if first_space >= 0:
            overlap = overlap[first_space + 1:]

        if not overlap:
            return text

        combined = f"{overlap} {text}".strip()

        if len(combined) <= self.chunk_size:
            return combined

        return text

    def split_document(
        self,
        document: Document,
    ) -> list[DocumentChunk]:
        """Split one document while preserving paragraph boundaries."""

        text = document.text.strip()

        if not text:
            return []

        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", text)
            if paragraph.strip()
        ]

        units = []

        for paragraph in paragraphs:
            units.extend(self._split_long_paragraph(paragraph))

        raw_chunks = []
        current = ""

        for unit in units:
            candidate = f"{current}\n\n{unit}".strip()

            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    raw_chunks.append(current)

                current = unit

        if current:
            raw_chunks.append(current)

        chunks = []

        for index, chunk_text in enumerate(raw_chunks):
            if index > 0:
                chunk_text = self._apply_overlap(
                    chunk_text,
                    raw_chunks[index - 1],
                )

            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.doc_id}_chunk_{index}",
                    doc_id=document.doc_id,
                    title=document.title,
                    text=chunk_text,
                    source_path=document.source_path,
                    chunk_index=index,
                )
            )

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

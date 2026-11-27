
import pytest

from app.services.chunker import DocumentChunker
from app.services.document_loader import Document


def make_document(text: str = "A" * 1200) -> Document:
    return Document(
        doc_id="test_document",
        title="Test Document",
        text=text,
        source_path="data/test_document.md",
    )


def test_chunker_generates_multiple_chunks():
    chunker = DocumentChunker(chunk_size=500, chunk_overlap=100)

    chunks = chunker.split_document(make_document())

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 500 for chunk in chunks)


def test_chunk_metadata_is_preserved():
    chunker = DocumentChunker()

    chunks = chunker.split_document(make_document())

    assert chunks[0].doc_id == "test_document"
    assert chunks[0].title == "Test Document"
    assert chunks[0].source_path == "data/test_document.md"


def test_chunk_ids_are_unique():
    chunker = DocumentChunker()

    chunks = chunker.split_document(make_document())

    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_document_returns_no_chunks():
    chunker = DocumentChunker()

    assert chunker.split_document(make_document("")) == []


def test_invalid_chunk_size_is_rejected():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=100)


def test_invalid_negative_overlap_is_rejected():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=100, chunk_overlap=-1)

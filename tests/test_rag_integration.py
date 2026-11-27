from app.services.rag_service import RAGService


def test_rag_generates_answer_with_sources():
    rag = RAGService()

    result = rag.answer(
        "How should investors verify reported company revenue?"
    )

    assert isinstance(result["answer"], str)
    assert len(result["answer"]) > 0

    assert isinstance(result["sources"], list)
    assert len(result["sources"]) > 0

    for source in result["sources"]:
        assert "doc_id" in source
        assert "chunk_id" in source
        assert "score" in source

def test_rag_abstains_when_answer_is_not_available():
    rag = RAGService()

    result = rag.answer(
        "What was the exact purchase price paid for Northstar Fund III?"
    )

    assert result["answer"] == (
        "I cannot answer this based on the available documents."
    )
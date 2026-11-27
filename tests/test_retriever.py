from app.services.document_loader import Document
from app.services.retriever import TfidfRetriever


def docs():
    return [
        Document(doc_id="fund_a", title="Fund A", text="Fund strategy focuses on healthcare buyouts.", source_path="a.md"),
        Document(doc_id="fund_b", title="Fund B", text="Infrastructure fund invests in renewable energy.", source_path="b.md"),
    ]


def test_retrieval_ranks_matching_document():
    result = TfidfRetriever(docs()).search("healthcare buyout strategy", 2)
    assert result
    assert result[0]["doc_id"] == "fund_a"


def test_blank_query_returns_no_results():
    assert TfidfRetriever(docs()).search("  ") == []


def test_empty_corpus_returns_no_results():
    assert TfidfRetriever([]).search("fund") == []


def test_top_k_is_applied():
    result = TfidfRetriever(docs()).search("fund", 1)
    assert len(result) <= 1

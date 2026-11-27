
import pytest

from app.agents.researcher import ResearchAgent


class FakeRetriever:
    def __init__(self, results=None):
        self.results = results or []
        self.queries = []

    def search(self, query, top_k=3):
        self.queries.append((query, top_k))
        return self.results[:top_k]


def sample_chunks():
    return [
        {
            "doc_id": "fund_report",
            "chunk_id": "fund_report_chunk_1",
            "title": "Fund Financial Report",
            "score": 0.91,
            "snippet": "The fund reported revenue of 120 million.",
        },
        {
            "doc_id": "risk_report",
            "chunk_id": "risk_report_chunk_2",
            "title": "Investment Risk Report",
            "score": 0.82,
            "snippet": "The portfolio has concentration risk.",
        },
    ]


def sample_tasks():
    return [
        {
            "task_id": 1,
            "description": "Review reported revenue",
            "objective": "Identify the financial evidence available.",
        }
    ]


def test_research_agent_retrieves_evidence():
    retriever = FakeRetriever(sample_chunks())
    agent = ResearchAgent(retriever=retriever)

    findings = agent.research(sample_tasks(), top_k=2)

    assert len(findings) == 1
    assert findings[0]["task_id"] == 1
    assert findings[0]["status"] == "EVIDENCE_FOUND"
    assert findings[0]["evidence_count"] == 2

    assert findings[0]["evidence"][0]["doc_id"] == "fund_report"
    assert findings[0]["evidence"][0]["chunk_id"] == "fund_report_chunk_1"


def test_research_agent_preserves_provenance():
    retriever = FakeRetriever(sample_chunks())
    agent = ResearchAgent(retriever=retriever)

    findings = agent.research(sample_tasks())

    evidence = findings[0]["evidence"][0]

    assert evidence["doc_id"] == "fund_report"
    assert evidence["chunk_id"] == "fund_report_chunk_1"
    assert evidence["title"] == "Fund Financial Report"
    assert evidence["score"] == 0.91
    assert "120 million" in evidence["snippet"]


def test_research_agent_builds_query_from_task():
    retriever = FakeRetriever(sample_chunks())
    agent = ResearchAgent(retriever=retriever)

    agent.research(sample_tasks())

    query, top_k = retriever.queries[0]

    assert query == (
        "Review reported revenue. "
        "Identify the financial evidence available."
    )
    assert top_k == 3


def test_research_agent_respects_top_k():
    retriever = FakeRetriever(sample_chunks())
    agent = ResearchAgent(retriever=retriever)

    findings = agent.research(sample_tasks(), top_k=1)

    assert findings[0]["evidence_count"] == 1


def test_research_agent_handles_no_evidence():
    retriever = FakeRetriever()
    agent = ResearchAgent(retriever=retriever)

    findings = agent.research(sample_tasks())

    assert findings[0]["status"] == "NO_EVIDENCE"
    assert findings[0]["evidence_count"] == 0
    assert findings[0]["evidence"] == []


def test_research_agent_rejects_empty_tasks():
    agent = ResearchAgent(retriever=FakeRetriever())

    with pytest.raises(ValueError, match="cannot be empty"):
        agent.research([])


def test_research_agent_rejects_invalid_task():
    agent = ResearchAgent(retriever=FakeRetriever())

    with pytest.raises(ValueError, match="description"):
        agent.research([
            {
                "task_id": 1,
                "description": "",
                "objective": "Review financial evidence",
            }
        ])


@pytest.mark.parametrize("top_k", [0, -1, 1.5, True])
def test_research_agent_rejects_invalid_top_k(top_k):
    agent = ResearchAgent(retriever=FakeRetriever())

    with pytest.raises(ValueError, match="positive integer"):
        agent.research(sample_tasks(), top_k=top_k)

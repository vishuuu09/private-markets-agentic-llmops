
from fastapi.testclient import TestClient

from app.main import app
from app.api.routes import (
    get_rag_service,
    get_research_workflow,
)


client = TestClient(app)


# ==================== FAKE RAG SERVICE ====================

class FakeRAGService:
    def answer(self, question, top_k=3):
        return {
            "answer": (
                "Revenue should be verified using financial "
                "statements and supporting evidence. [S1]"
            ),
            "sources": [
                {
                    "source_id": "S1",
                    "doc_id": "northstar_fund",
                    "chunk_id": "northstar_fund_chunk_0",
                    "title": "Northstar Fund",
                    "score": 0.85,
                }
            ],
            "verification": {
                "status": "VERIFIED",
                "claim_count": 1,
                "supported_count": 1,
                "unsupported_count": 0,
                "uncertain_count": 0,
                "claims": [
                    {
                        "claim": (
                            "Revenue should be verified using financial "
                            "statements and supporting evidence. [S1]"
                        ),
                        "citations": ["S1"],
                        "verdict": "SUPPORTED",
                        "reason": "The evidence supports the claim.",
                    }
                ],
            },
        }


# ==================== FAKE AGENTIC WORKFLOW ====================

class FakeResearchWorkflow:
    def run(self, question):
        return {
            "question": question,
            "status": "COMPLETED",
            "research_plan": [
                {
                    "task_id": 1,
                    "description": "Review fund revenue",
                    "objective": "Identify reported revenue evidence.",
                }
            ],
            "research_findings": [
                {
                    "task_id": 1,
                    "query": "Review fund revenue",
                    "evidence_count": 1,
                    "evidence": [
                        {
                            "doc_id": "sample_report",
                            "chunk_id": "sample_chunk_1",
                            "title": "Sample Report",
                            "score": 0.90,
                            "snippet": "Sample supporting evidence.",
                        }
                    ],
                    "status": "EVIDENCE_FOUND",
                }
            ],
            "research_analysis": {
                "summary": "Analysis based on retrieved evidence.",
                "findings": [
                    {
                        "claim": "Sample evidence was retrieved.",
                        "evidence": [
                            {
                                "doc_id": "sample_report",
                                "chunk_id": "sample_chunk_1",
                                "title": "Sample Report",
                                "snippet": "Sample supporting evidence.",
                            }
                        ],
                        "interpretation": "Documented fact",
                    }
                ],
                "evidence_gaps": [],
            },
            "verification": {
                "status": "VERIFIED",
                "claim_count": 1,
                "supported_count": 1,
                "unsupported_count": 0,
                "uncertain_count": 0,
                "claims": [
                    {
                        "finding_id": 1,
                        "claim": "Sample evidence was retrieved.",
                        "verdict": "SUPPORTED",
                        "reason": (
                            "The assigned evidence supports the claim."
                        ),
                    }
                ],
            },
            "requires_human_review": False,
            "errors": [],
        }


class FailingResearchWorkflow:
    def run(self, question):
        return {
            "question": question,
            "status": "FAILED",
            "errors": ["Planning failed: simulated failure"],
        }


# ==================== EXISTING API TESTS ====================

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_search_endpoint_returns_schema():
    response = client.post(
        "/documents/search",
        json={
            "query": "private equity due diligence",
            "top_k": 3,
            "retrieval_method": "tfidf",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert "query" in data
    assert "results" in data
    assert "count" in data
    assert "retrieval_method" in data
    assert "caveat" in data


def test_semantic_search_endpoint():
    response = client.post(
        "/documents/search",
        json={
            "query": "investment risks in private markets",
            "top_k": 3,
            "retrieval_method": "semantic",
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["retrieval_method"] == (
        "Sentence Transformers semantic retrieval"
    )
    assert isinstance(data["results"], list)


def test_search_rejects_empty_query():
    response = client.post(
        "/documents/search",
        json={
            "query": "",
            "top_k": 3,
        },
    )

    assert response.status_code == 422


def test_search_rejects_invalid_top_k():
    response = client.post(
        "/documents/search",
        json={
            "query": "private equity",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_search_rejects_invalid_retrieval_method():
    response = client.post(
        "/documents/search",
        json={
            "query": "private equity",
            "top_k": 3,
            "retrieval_method": "invalid",
        },
    )

    assert response.status_code == 422


# ==================== RAG API TESTS ====================

def test_rag_answer_endpoint_returns_answer_and_verification():
    app.dependency_overrides[get_rag_service] = FakeRAGService

    try:
        response = client.post(
            "/rag/answer",
            json={
                "question": (
                    "How should investors verify reported company revenue?"
                ),
                "top_k": 3,
            },
        )

        assert response.status_code == 200

        data = response.json()

        assert "question" in data
        assert "answer" in data
        assert "sources" in data
        assert "verification" in data

        assert data["source_count"] == 1
        assert data["sources"][0]["source_id"] == "S1"
        assert data["sources"][0]["doc_id"] == "northstar_fund"
        assert (
            data["sources"][0]["chunk_id"]
            == "northstar_fund_chunk_0"
        )

        verification = data["verification"]

        assert verification["status"] == "VERIFIED"
        assert verification["claim_count"] == 1
        assert verification["supported_count"] == 1
        assert verification["unsupported_count"] == 0
        assert verification["uncertain_count"] == 0

        claim = verification["claims"][0]

        assert claim["verdict"] == "SUPPORTED"
        assert claim["citations"] == ["S1"]
        assert "supports" in claim["reason"]

    finally:
        app.dependency_overrides.clear()


def test_rag_answer_endpoint_rejects_invalid_top_k():
    response = client.post(
        "/rag/answer",
        json={
            "question": "Explain revenue verification",
            "top_k": 0,
        },
    )

    assert response.status_code == 422


def test_rag_answer_endpoint_rejects_empty_question():
    response = client.post(
        "/rag/answer",
        json={
            "question": "",
            "top_k": 3,
        },
    )

    assert response.status_code == 422


# ==================== AGENTIC RESEARCH API TESTS ====================

def test_agentic_research_endpoint_returns_complete_analysis():
    app.dependency_overrides[get_research_workflow] = (
        lambda: FakeResearchWorkflow()
    )

    try:
        question = "Evaluate private fund revenue quality."

        response = client.post(
            "/agentic/research",
            json={"question": question},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["question"] == question
        assert data["status"] == "COMPLETED"
        assert len(data["research_plan"]) == 1
        assert len(data["research_findings"]) == 1

        assert data["research_analysis"]["summary"] == (
            "Analysis based on retrieved evidence."
        )

        assert data["errors"] == []

        # Verify agentic research verification response
        verification = data["verification"]

        assert verification["status"] == "VERIFIED"
        assert verification["claim_count"] == 1
        assert verification["supported_count"] == 1
        assert verification["unsupported_count"] == 0
        assert verification["uncertain_count"] == 0

        assert (
            verification["claims"][0]["verdict"]
            == "SUPPORTED"
        )

        assert data["requires_human_review"] is False

    finally:
        app.dependency_overrides.clear()


def test_agentic_research_endpoint_preserves_evidence_provenance():
    app.dependency_overrides[get_research_workflow] = (
        lambda: FakeResearchWorkflow()
    )

    try:
        response = client.post(
            "/agentic/research",
            json={"question": "Review fund revenue."},
        )

        assert response.status_code == 200

        evidence = (
            response.json()["research_findings"][0]["evidence"][0]
        )

        assert evidence["doc_id"] == "sample_report"
        assert evidence["chunk_id"] == "sample_chunk_1"

    finally:
        app.dependency_overrides.clear()


def test_agentic_research_endpoint_handles_workflow_failure():
    app.dependency_overrides[get_research_workflow] = (
        lambda: FailingResearchWorkflow()
    )

    try:
        response = client.post(
            "/agentic/research",
            json={"question": "Evaluate fund performance."},
        )

        assert response.status_code == 200

        data = response.json()

        assert data["status"] == "FAILED"
        assert data["errors"]
        assert data["research_plan"] == []
        assert data["research_findings"] == []
        assert data["research_analysis"] is None

        # Verify response defaults when workflow omits these fields
        assert data["verification"] is None
        assert data["requires_human_review"] is False

    finally:
        app.dependency_overrides.clear()


def test_agentic_research_endpoint_rejects_empty_question():
    response = client.post(
        "/agentic/research",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_agentic_research_endpoint_rejects_missing_question():
    response = client.post(
        "/agentic/research",
        json={},
    )

    assert response.status_code == 422

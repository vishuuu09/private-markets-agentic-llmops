
import pytest

from app.services.rag_service import (
    RAGService,
    ABSTENTION_RESPONSE,
)


class FakeRetriever:
    def search(self, query, top_k):
        return [
            {
                "doc_id": "northstar_fund",
                "chunk_id": "northstar_fund_chunk_0",
                "title": "Northstar Fund",
                "snippet": (
                    "The fund follows a documented due diligence process."
                ),
                "score": 0.85,
            }
        ]


class FakeLLM:
    def __init__(self, response=None):
        self.response = response or (
            "The fund follows a documented due diligence process. [S1]"
        )

    def generate(self, prompt, system_prompt=None):
        return self.response


class FakeVerifier:
    def __init__(self, verdict="SUPPORTED", reason="Evidence supports the claim."):
        self.verdict = verdict
        self.reason = reason
        self.calls = []

    def verify_claim(self, claim, evidence):
        self.calls.append({
            "claim": claim,
            "evidence": evidence,
        })

        return {
            "verdict": self.verdict,
            "reason": self.reason,
        }


def test_rag_rejects_empty_question():
    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=FakeVerifier(),
    )

    with pytest.raises(ValueError, match="Question cannot be empty"):
        rag.answer("   ")


def test_rag_rejects_invalid_top_k():
    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=FakeVerifier(),
    )

    with pytest.raises(ValueError, match="top_k must be at least 1"):
        rag.answer("Explain due diligence", top_k=0)


def test_rag_returns_answer_and_source_metadata():
    verifier = FakeVerifier()

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=verifier,
    )

    result = rag.answer("Explain due diligence")

    assert result["answer"] == (
        "The fund follows a documented due diligence process. [S1]"
    )

    assert len(result["sources"]) == 1
    assert result["sources"][0]["source_id"] == "S1"
    assert result["sources"][0]["doc_id"] == "northstar_fund"
    assert (
        result["sources"][0]["chunk_id"]
        == "northstar_fund_chunk_0"
    )

    assert result["verification"]["status"] == "VERIFIED"
    assert result["verification"]["claim_count"] == 1
    assert result["verification"]["supported_count"] == 1
    assert result["verification"]["unsupported_count"] == 0
    assert result["verification"]["uncertain_count"] == 0

    assert len(verifier.calls) == 1
    assert "due diligence process" in verifier.calls[0]["evidence"]


def test_rag_flags_unsupported_claim():
    verifier = FakeVerifier(
        verdict="UNSUPPORTED",
        reason="The evidence does not establish the claim.",
    )

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=verifier,
    )

    result = rag.answer("Explain due diligence")

    assert result["verification"]["status"] == "REQUIRES_REVIEW"
    assert result["verification"]["unsupported_count"] == 1


def test_rag_marks_uncertain_claim():
    verifier = FakeVerifier(
        verdict="UNCERTAIN",
        reason="The evidence is ambiguous.",
    )

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=verifier,
    )

    result = rag.answer("Explain due diligence")

    assert result["verification"]["status"] == "UNCERTAIN"
    assert result["verification"]["uncertain_count"] == 1


def test_rag_marks_claim_without_citation_uncertain():
    verifier = FakeVerifier()

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(
            "The fund follows a documented due diligence process."
        ),
        verifier=verifier,
    )

    result = rag.answer("Explain due diligence")

    assert result["verification"]["status"] == "UNCERTAIN"
    assert result["verification"]["uncertain_count"] == 1

    # The verifier must not be called without cited evidence.
    assert verifier.calls == []


def test_rag_rejects_unknown_source_citation():
    verifier = FakeVerifier()

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(
            "The fund follows a documented due diligence process. [S9]"
        ),
        verifier=verifier,
    )

    result = rag.answer("Explain due diligence")

    assert result["verification"]["status"] == "REQUIRES_REVIEW"
    assert result["verification"]["unsupported_count"] == 1
    assert result["sources"] == []
    assert verifier.calls == []


def test_rag_handles_verifier_failure():
    class FailingVerifier:
        def verify_claim(self, claim, evidence):
            raise RuntimeError("Verifier unavailable")

    rag = RAGService(
        retriever=FakeRetriever(),
        llm=FakeLLM(),
        verifier=FailingVerifier(),
    )

    result = rag.answer("Explain due diligence")

    assert result["verification"]["status"] == "UNCERTAIN"
    assert result["verification"]["uncertain_count"] == 1


class EmptyRetriever:
    def search(self, query, top_k):
        return []


def test_rag_abstains_when_no_chunks_are_retrieved():
    rag = RAGService(
        retriever=EmptyRetriever(),
        llm=FakeLLM(),
        verifier=FakeVerifier(),
    )

    result = rag.answer("Unknown information")

    assert result["answer"] == ABSTENTION_RESPONSE
    assert result["sources"] == []
    assert result["verification"]["status"] == "NOT_VERIFIED"


class AbstentionFakeLLM:
    def generate(self, prompt, system_prompt=None):
        return (
            ABSTENTION_RESPONSE
            + " There is no mention of this in the retrieved evidence."
        )


def test_rag_normalizes_abstention_response():
    rag = RAGService(
        retriever=FakeRetriever(),
        llm=AbstentionFakeLLM(),
        verifier=FakeVerifier(),
    )

    result = rag.answer("What was the exact purchase price?")

    assert result["answer"] == ABSTENTION_RESPONSE
    assert result["sources"] == []
    assert result["verification"]["status"] == "NOT_VERIFIED"

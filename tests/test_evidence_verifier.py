
import pytest

from app.services.evidence_verifier import EvidenceVerifier


class FakeLLM:
    def __init__(self, response):
        self.response = response

    def generate(self, prompt, system_prompt=None):
        return self.response


def test_verifier_returns_supported():
    llm = FakeLLM(
        """
        {
            "verdict": "SUPPORTED",
            "reason": "The evidence directly confirms the claim."
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)

    result = verifier.verify_claim(
        claim="Revenue must be independently reviewed.",
        evidence="Reported company revenue must be independently reviewed.",
    )

    assert result["verdict"] == "SUPPORTED"
    assert "confirms" in result["reason"]


def test_verifier_returns_unsupported():
    llm = FakeLLM(
        """
        {
            "verdict": "UNSUPPORTED",
            "reason": "The evidence does not establish the claim."
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)

    result = verifier.verify_claim(
        claim="The company generated $50 million in revenue.",
        evidence="The company operates in healthcare technology.",
    )

    assert result["verdict"] == "UNSUPPORTED"


def test_verifier_handles_uncertain_result():
    llm = FakeLLM(
        """
        {
            "verdict": "UNCERTAIN",
            "reason": "The evidence is ambiguous."
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)

    result = verifier.verify_claim(
        claim="The investment will generate strong returns.",
        evidence="The investment strategy focuses on long-term growth.",
    )

    assert result["verdict"] == "UNCERTAIN"


def test_verifier_handles_invalid_json():
    llm = FakeLLM("This is not valid JSON.")

    verifier = EvidenceVerifier(llm=llm)

    result = verifier.verify_claim(
        claim="Revenue was verified.",
        evidence="Revenue verification documents were reviewed.",
    )

    assert result["verdict"] == "UNCERTAIN"


def test_verifier_rejects_empty_claim():
    verifier = EvidenceVerifier(llm=FakeLLM("{}"))

    with pytest.raises(ValueError, match="Claim cannot be empty"):
        verifier.verify_claim(
            claim=" ",
            evidence="Some evidence.",
        )


def test_verifier_rejects_empty_evidence():
    verifier = EvidenceVerifier(llm=FakeLLM("{}"))

    with pytest.raises(ValueError, match="Evidence cannot be empty"):
        verifier.verify_claim(
            claim="Revenue was verified.",
            evidence=" ",
        )


def test_verifier_handles_invalid_verdict():
    llm = FakeLLM(
        """
        {
            "verdict": "MAYBE",
            "reason": "The claim might be true."
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)

    result = verifier.verify_claim(
        claim="Revenue was verified.",
        evidence="Revenue records were reviewed.",
    )

    assert result["verdict"] == "UNCERTAIN"


def sample_findings():
    return [
        {
            "claim": "Revenue is supported by customer invoices.",
            "evidence": [
                {
                    "doc_id": "report_1",
                    "chunk_id": "chunk_1",
                    "snippet": "Customer invoices provide evidence of reported revenue.",
                }
            ],
        },
        {
            "claim": "Cash collections should be reconciled.",
            "evidence": [
                {
                    "doc_id": "report_2",
                    "chunk_id": "chunk_2",
                    "snippet": "Reported revenue should be reconciled with cash collections.",
                }
            ],
        },
    ]


def test_batch_verifier_returns_verified_when_all_supported():
    llm = FakeLLM(
        """
        {
            "results": [
                {
                    "finding_id": 1,
                    "verdict": "SUPPORTED",
                    "reason": "Invoices are identified as revenue evidence."
                },
                {
                    "finding_id": 2,
                    "verdict": "SUPPORTED",
                    "reason": "The evidence explicitly requires reconciliation."
                }
            ]
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)
    result = verifier.verify_findings(sample_findings())

    assert result["status"] == "VERIFIED"
    assert result["finding_count"] == 2
    assert result["supported_count"] == 2
    assert result["unsupported_count"] == 0


def test_batch_verifier_requires_review_for_unsupported_finding():
    llm = FakeLLM(
        """
        {
            "results": [
                {
                    "finding_id": 1,
                    "verdict": "SUPPORTED",
                    "reason": "Evidence supports the claim."
                },
                {
                    "finding_id": 2,
                    "verdict": "UNSUPPORTED",
                    "reason": "Evidence does not establish the claim."
                }
            ]
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)
    result = verifier.verify_findings(sample_findings())

    assert result["status"] == "REQUIRES_REVIEW"
    assert result["supported_count"] == 1
    assert result["unsupported_count"] == 1


def test_batch_verifier_marks_missing_results_uncertain():
    llm = FakeLLM(
        """
        {
            "results": [
                {
                    "finding_id": 1,
                    "verdict": "SUPPORTED",
                    "reason": "Evidence supports the claim."
                }
            ]
        }
        """
    )

    verifier = EvidenceVerifier(llm=llm)
    result = verifier.verify_findings(sample_findings())

    assert result["status"] == "UNCERTAIN"
    assert result["supported_count"] == 1
    assert result["uncertain_count"] == 1
    assert result["results"][1]["verdict"] == "UNCERTAIN"


def test_batch_verifier_handles_invalid_json():
    verifier = EvidenceVerifier(
        llm=FakeLLM("This is not valid JSON.")
    )

    result = verifier.verify_findings(sample_findings())

    assert result["status"] == "UNCERTAIN"
    assert result["finding_count"] == 2
    assert result["uncertain_count"] == 2


def test_batch_verifier_keeps_evidence_separate():
    class TrackingLLM:
        def __init__(self):
            self.prompt = None

        def generate(self, prompt, system_prompt=None):
            self.prompt = prompt

            return """
            {
                "results": [
                    {
                        "finding_id": 1,
                        "verdict": "SUPPORTED",
                        "reason": "First evidence supports first claim."
                    },
                    {
                        "finding_id": 2,
                        "verdict": "SUPPORTED",
                        "reason": "Second evidence supports second claim."
                    }
                ]
            }
            """

    llm = TrackingLLM()
    verifier = EvidenceVerifier(llm=llm)

    findings = [
        {
            "claim": "First claim.",
            "evidence": [
                {
                    "doc_id": "doc_1",
                    "chunk_id": "chunk_1",
                    "snippet": "FIRST_EVIDENCE_ONLY",
                }
            ],
        },
        {
            "claim": "Second claim.",
            "evidence": [
                {
                    "doc_id": "doc_2",
                    "chunk_id": "chunk_2",
                    "snippet": "SECOND_EVIDENCE_ONLY",
                }
            ],
        },
    ]

    verifier.verify_findings(findings)

    assert "FIRST_EVIDENCE_ONLY" in llm.prompt
    assert "SECOND_EVIDENCE_ONLY" in llm.prompt

    first_section = llm.prompt.split('"finding_id":2')[0]
    second_section = llm.prompt.split('"finding_id":2')[1]

    assert "FIRST_EVIDENCE_ONLY" in first_section
    assert "SECOND_EVIDENCE_ONLY" not in first_section
    assert "SECOND_EVIDENCE_ONLY" in second_section
    assert "FIRST_EVIDENCE_ONLY" not in second_section

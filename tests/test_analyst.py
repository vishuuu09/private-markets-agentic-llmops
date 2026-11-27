
import json
import pytest

from app.agents.analyst import AnalystAgent


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.last_prompt = None

    def generate(self, prompt, system_prompt=None):
        self.last_prompt = prompt
        return self.response


def sample_research_findings():
    return [
        {
            "task_id": 1,
            "query": "Review fund revenue",
            "evidence_count": 1,
            "status": "EVIDENCE_FOUND",
            "evidence": [
                {
                    "doc_id": "fund_report",
                    "chunk_id": "fund_report_chunk_1",
                    "title": "Fund Financial Report",
                    "score": 0.91,
                    "snippet": "The fund reported revenue of 120 million.",
                }
            ],
        }
    ]


def valid_analysis():
    return json.dumps({
        "summary": "The report states revenue of 120 million.",
        "findings": [
            {
                "claim": "Reported revenue was 120 million.",
                "evidence": [
                    {
                        "doc_id": "fund_report",
                        "chunk_id": "fund_report_chunk_1",
                    }
                ],
                "interpretation": "Documented fact",
            }
        ],
        "evidence_gaps": [
            "Independent revenue verification is unavailable."
        ],
    })


def test_analyst_generates_structured_analysis():
    agent = AnalystAgent(llm=FakeLLM(valid_analysis()))

    result = agent.analyze(sample_research_findings())

    assert result["summary"]
    assert len(result["findings"]) == 1
    assert len(result["evidence_gaps"]) == 1


def test_analyst_preserves_evidence_provenance():
    agent = AnalystAgent(llm=FakeLLM(valid_analysis()))

    result = agent.analyze(sample_research_findings())

    evidence = result["findings"][0]["evidence"][0]

    assert evidence["doc_id"] == "fund_report"
    assert evidence["chunk_id"] == "fund_report_chunk_1"
    assert evidence["title"] == "Fund Financial Report"


def test_analyst_includes_evidence_in_prompt():
    llm = FakeLLM(valid_analysis())
    agent = AnalystAgent(llm=llm)

    agent.analyze(sample_research_findings())

    assert "fund_report_chunk_1" in llm.last_prompt
    assert "120 million" in llm.last_prompt


def test_analyst_rejects_empty_research_findings():
    agent = AnalystAgent(llm=FakeLLM(valid_analysis()))

    with pytest.raises(ValueError, match="cannot be empty"):
        agent.analyze([])


def test_analyst_rejects_invalid_json():
    agent = AnalystAgent(llm=FakeLLM("Not valid JSON"))

    with pytest.raises(ValueError, match="invalid JSON"):
        agent.analyze(sample_research_findings())


def test_analyst_rejects_missing_evidence():
    agent = AnalystAgent(llm=FakeLLM(valid_analysis()))

    findings = [
        {
            "task_id": 1,
            "evidence": [],
        }
    ]

    with pytest.raises(ValueError, match="No supporting evidence"):
        agent.analyze(findings)


def test_analyst_rejects_unretrieved_source_reference():
    invalid_response = json.dumps({
        "summary": "Revenue was 120 million.",
        "findings": [
            {
                "claim": "Revenue was 120 million.",
                "evidence": [
                    {
                        "doc_id": "unknown_document",
                        "chunk_id": "unknown_chunk",
                    }
                ],
                "interpretation": "Documented fact",
            }
        ],
        "evidence_gaps": [],
    })

    agent = AnalystAgent(llm=FakeLLM(invalid_response))

    with pytest.raises(
        ValueError,
        match="not retrieved",
    ):
        agent.analyze(sample_research_findings())


def test_analyst_rejects_finding_without_evidence():
    response = json.dumps({
        "summary": "Research summary.",
        "findings": [
            {
                "claim": "Unsupported claim.",
                "evidence": [],
                "interpretation": "Interpretation",
            }
        ],
        "evidence_gaps": [],
    })

    agent = AnalystAgent(llm=FakeLLM(response))

    with pytest.raises(ValueError, match="must cite supporting evidence"):
        agent.analyze(sample_research_findings())


def test_analyst_rejects_invalid_summary():
    response = json.dumps({
        "summary": "",
        "findings": [],
        "evidence_gaps": [],
    })

    agent = AnalystAgent(llm=FakeLLM(response))

    with pytest.raises(ValueError, match="invalid summary"):
        agent.analyze(sample_research_findings())


def test_analyst_handles_empty_findings_with_evidence_gaps():
    response = json.dumps({
        "summary": "Insufficient evidence to establish a conclusion.",
        "findings": [],
        "evidence_gaps": [
            "Independent financial statements are unavailable."
        ],
    })

    agent = AnalystAgent(llm=FakeLLM(response))

    result = agent.analyze(sample_research_findings())

    assert result["findings"] == []
    assert len(result["evidence_gaps"]) == 1

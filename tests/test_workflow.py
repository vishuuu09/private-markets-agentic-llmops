
import pytest

from app.agents.workflow import ResearchWorkflow


class FakePlanner:
    def plan(self, question):
        return [
            {
                "task_id": 1,
                "description": "Review revenue",
                "objective": "Identify reported revenue evidence.",
            },
            {
                "task_id": 2,
                "description": "Review financial risks",
                "objective": "Identify documented investment risks.",
            },
        ]


class FakeResearcher:
    def research(self, tasks, top_k=3):
        return [
            {
                "task_id": task["task_id"],
                "query": task["description"],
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
            for task in tasks
        ]


class FakeAnalyst:
    def analyze(self, research_findings):
        return {
            "summary": "Analysis based on retrieved evidence.",
            "findings": [
                {
                    "claim": "Sample evidence was retrieved.",
                    "evidence": [
                        {
                            "doc_id": "sample_report",
                            "chunk_id": "sample_chunk_1",
                            "snippet": "Sample supporting evidence.",
                        }
                    ],
                    "interpretation": "Documented fact",
                }
            ],
            "evidence_gaps": [],
        }


class FakeVerifier:
    def __init__(self, status="VERIFIED"):
        self.status = status
        self.received_findings = None

    def verify_findings(self, findings):
        self.received_findings = findings

        verdict = (
            "SUPPORTED"
            if self.status == "VERIFIED"
            else "UNSUPPORTED"
        )

        return {
            "status": self.status,
            "finding_count": len(findings),
            "supported_count": (
                len(findings) if verdict == "SUPPORTED" else 0
            ),
            "unsupported_count": (
                len(findings) if verdict == "UNSUPPORTED" else 0
            ),
            "uncertain_count": 0,
            "results": [
                {
                    "finding_id": index,
                    "claim": finding["claim"],
                    "verdict": verdict,
                    "reason": "Test verification result.",
                }
                for index, finding in enumerate(findings, start=1)
            ],
        }


class FailingPlanner:
    def plan(self, question):
        raise RuntimeError("Simulated planner failure")


class FailingResearcher:
    def research(self, tasks, top_k=3):
        raise RuntimeError("Simulated researcher failure")


class FailingAnalyst:
    def analyze(self, research_findings):
        raise RuntimeError("Simulated analyst failure")


def create_workflow(
    planner=None,
    researcher=None,
    analyst=None,
    verifier=None,
):
    return ResearchWorkflow(
        planner=planner or FakePlanner(),
        researcher=researcher or FakeResearcher(),
        analyst=analyst or FakeAnalyst(),
        verifier=verifier or FakeVerifier(),
    )


def test_workflow_runs_all_three_agents_and_verifier():
    workflow = create_workflow()

    result = workflow.run(
        "Evaluate the financial performance of a private fund."
    )

    assert result["status"] == "COMPLETED"
    assert len(result["research_plan"]) == 2
    assert len(result["research_findings"]) == 2
    assert result["research_analysis"]["summary"] == (
        "Analysis based on retrieved evidence."
    )
    assert result["verification"]["status"] == "VERIFIED"
    assert result["requires_human_review"] is False


def test_workflow_preserves_original_question():
    workflow = create_workflow()
    question = "Evaluate fund revenue quality."

    result = workflow.run(question)

    assert result["question"] == question


def test_workflow_passes_planned_tasks_to_researcher():
    workflow = create_workflow()

    result = workflow.run("Review fund risks.")

    task_ids = [
        finding["task_id"]
        for finding in result["research_findings"]
    ]

    assert task_ids == [1, 2]


def test_workflow_passes_research_findings_to_analyst():
    class TrackingAnalyst:
        def __init__(self):
            self.received_findings = None

        def analyze(self, research_findings):
            self.received_findings = research_findings
            return FakeAnalyst().analyze(research_findings)

    analyst = TrackingAnalyst()
    workflow = create_workflow(analyst=analyst)

    result = workflow.run("Review fund performance.")

    assert analyst.received_findings == result["research_findings"]
    assert "research_analysis" in result


def test_workflow_passes_analysis_to_verifier():
    verifier = FakeVerifier()
    workflow = create_workflow(verifier=verifier)

    result = workflow.run("Review fund performance.")

    assert verifier.received_findings == (
        result["research_analysis"]["findings"]
    )


def test_workflow_requires_review_for_unsupported_findings():
    workflow = create_workflow(
        verifier=FakeVerifier(status="REQUIRES_REVIEW")
    )

    result = workflow.run("Review fund performance.")

    assert result["status"] == "REQUIRES_HUMAN_REVIEW"
    assert result["requires_human_review"] is True
    assert result["verification"]["status"] == "REQUIRES_REVIEW"


def test_workflow_requires_review_for_uncertain_findings():
    workflow = create_workflow(
        verifier=FakeVerifier(status="UNCERTAIN")
    )

    result = workflow.run("Review fund performance.")

    assert result["status"] == "REQUIRES_HUMAN_REVIEW"
    assert result["requires_human_review"] is True


def test_workflow_stops_after_planning_failure():
    workflow = create_workflow(planner=FailingPlanner())

    result = workflow.run("Evaluate fund performance.")

    assert result["status"] == "FAILED"
    assert "research_plan" not in result
    assert "research_findings" not in result
    assert "research_analysis" not in result
    assert "Planning failed" in result["errors"][0]


def test_workflow_stops_after_research_failure():
    workflow = create_workflow(researcher=FailingResearcher())

    result = workflow.run("Evaluate fund performance.")

    assert result["status"] == "FAILED"
    assert "research_plan" in result
    assert "research_findings" not in result
    assert "research_analysis" not in result
    assert "Research retrieval failed" in result["errors"][0]


def test_workflow_handles_analyst_failure():
    workflow = create_workflow(analyst=FailingAnalyst())

    result = workflow.run("Evaluate fund performance.")

    assert result["status"] == "FAILED"
    assert "research_plan" in result
    assert "research_findings" in result
    assert "research_analysis" not in result
    assert "Research analysis failed" in result["errors"][0]


def test_workflow_handles_verifier_failure():
    class FailingVerifier:
        def verify_findings(self, findings):
            raise RuntimeError("Simulated verifier failure")

    workflow = create_workflow(verifier=FailingVerifier())

    result = workflow.run("Review fund performance.")

    assert result["status"] == "REQUIRES_HUMAN_REVIEW"
    assert result["requires_human_review"] is True
    assert "Evidence verification failed" in result["errors"][0]


def test_workflow_rejects_empty_question():
    workflow = create_workflow()

    with pytest.raises(
        ValueError,
        match="Research question cannot be empty",
    ):
        workflow.run("   ")

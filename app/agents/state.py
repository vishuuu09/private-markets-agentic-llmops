
from typing import Any, TypedDict


class ResearchState(TypedDict, total=False):
    """
    Shared state passed between agents in the research workflow.
    """

    # Original user request
    question: str

    # Planner output
    research_plan: list[dict[str, Any]]

    # Retrieval output
    retrieved_documents: list[dict[str, Any]]

    # Research output
    research_findings: list[dict[str, Any]]

    # Analyst output
    research_analysis: dict[str, Any]

    # Generated response
    draft_answer: str

    # Evidence verification
    verification: dict[str, Any]

    # Workflow control
    status: str
    errors: list[str]
    retry_count: int

    # Final output
    final_answer: str
    requires_human_review: bool

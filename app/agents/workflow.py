
from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.state import ResearchState
from app.agents.planner import PlannerAgent
from app.agents.researcher import ResearchAgent
from app.agents.analyst import AnalystAgent
from app.services.evidence_verifier import EvidenceVerifier


class ResearchWorkflow:
    """
    Coordinates planning, retrieval, analysis, and
    independent evidence verification through LangGraph.
    """

    def __init__(
        self,
        planner=None,
        researcher=None,
        analyst=None,
        verifier=None,
    ):
        self.planner = planner or PlannerAgent()
        self.researcher = researcher or ResearchAgent()
        self.analyst = analyst or AnalystAgent()
        self.verifier = verifier or EvidenceVerifier()

        graph = StateGraph(ResearchState)

        graph.add_node("planner", self.plan_research)
        graph.add_node("researcher", self.retrieve_evidence)
        graph.add_node("analyst", self.analyze_research)
        graph.add_node("verifier", self.verify_research)

        graph.add_edge(START, "planner")
        graph.add_edge("planner", "researcher")
        graph.add_edge("researcher", "analyst")
        graph.add_edge("analyst", "verifier")
        graph.add_edge("verifier", END)

        self.graph = graph.compile()

    def plan_research(self, state: ResearchState) -> dict[str, Any]:
        """Generate research tasks from the user's question."""

        question = state.get("question", "").strip()

        if not question:
            return {
                "status": "FAILED",
                "errors": ["Research question cannot be empty."],
            }

        try:
            tasks = self.planner.plan(question)

            return {
                "research_plan": tasks,
                "status": "PLANNED",
                "errors": [],
            }

        except Exception as exc:
            return {
                "status": "FAILED",
                "errors": [f"Planning failed: {str(exc)}"],
            }

    def retrieve_evidence(
        self,
        state: ResearchState,
    ) -> dict[str, Any]:
        """Retrieve evidence for every planned research task."""

        if state.get("status") != "PLANNED":
            return {}

        try:
            findings = self.researcher.research(
                tasks=state["research_plan"],
                top_k=3,
            )

            return {
                "research_findings": findings,
                "status": "RESEARCHED",
            }

        except Exception as exc:
            return {
                "status": "FAILED",
                "errors": [
                    *state.get("errors", []),
                    f"Research retrieval failed: {str(exc)}",
                ],
            }

    def analyze_research(
        self,
        state: ResearchState,
    ) -> dict[str, Any]:
        """Synthesize retrieved evidence into structured analysis."""

        if state.get("status") != "RESEARCHED":
            return {}

        try:
            analysis = self.analyst.analyze(
                research_findings=state["research_findings"]
            )

            return {
                "research_analysis": analysis,
                "status": "ANALYZED",
            }

        except Exception as exc:
            return {
                "status": "FAILED",
                "errors": [
                    *state.get("errors", []),
                    f"Research analysis failed: {str(exc)}",
                ],
            }

    def verify_research(
        self,
        state: ResearchState,
    ) -> dict[str, Any]:
        """
        Verify every analyst finding against its own
        cited evidence before accepting the analysis.
        """

        if state.get("status") != "ANALYZED":
            return {}

        try:
            analysis = state["research_analysis"]
            findings = analysis.get("findings", [])

            verification = self.verifier.verify_findings(findings)

            verified = verification.get("status") == "VERIFIED"

            return {
                "verification": verification,
                "requires_human_review": not verified,
                "status": (
                    "COMPLETED"
                    if verified
                    else "REQUIRES_HUMAN_REVIEW"
                ),
            }

        except Exception as exc:
            return {
                "status": "REQUIRES_HUMAN_REVIEW",
                "requires_human_review": True,
                "errors": [
                    *state.get("errors", []),
                    f"Evidence verification failed: {str(exc)}",
                ],
            }

    def run(self, question: str) -> ResearchState:
        """Execute the complete research workflow."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Research question cannot be empty.")

        initial_state: ResearchState = {
            "question": question.strip(),
            "status": "STARTED",
            "errors": [],
            "retry_count": 0,
            "requires_human_review": False,
        }

        return self.graph.invoke(initial_state)

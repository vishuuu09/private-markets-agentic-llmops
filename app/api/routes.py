
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.core.config import settings
from app.services.document_loader import load_documents
from app.services.retriever import TfidfRetriever
from app.services.semantic_retriever import SemanticRetriever
from app.services.rag_service import RAGService
from app.agents.workflow import ResearchWorkflow


router = APIRouter()


# ==================== SEARCH API SCHEMAS ====================

class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    retrieval_method: Literal["tfidf", "semantic"] = "tfidf"


class SearchResponse(BaseModel):
    query: str
    results: list[dict]
    count: int
    retrieval_method: str
    caveat: str = (
        "Similarity scores indicate retrieval relevance, "
        "not factual accuracy or confidence."
    )


# ==================== RAG API SCHEMAS ====================

class RAGAnswerRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class RAGSource(BaseModel):
    source_id: str
    doc_id: str
    chunk_id: str
    title: str
    score: float


class ClaimVerification(BaseModel):
    claim: str
    citations: list[str]
    verdict: Literal["SUPPORTED", "UNSUPPORTED", "UNCERTAIN"]
    reason: str


class VerificationSummary(BaseModel):
    status: Literal[
        "VERIFIED",
        "REQUIRES_REVIEW",
        "UNCERTAIN",
        "NOT_VERIFIED",
    ]
    claim_count: int
    supported_count: int
    unsupported_count: int
    uncertain_count: int
    claims: list[ClaimVerification]


class RAGAnswerResponse(BaseModel):
    question: str
    answer: str
    sources: list[RAGSource]
    source_count: int
    verification: VerificationSummary


# ==================== AGENTIC RESEARCH API SCHEMAS ====================

class AgenticResearchRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AgenticResearchResponse(BaseModel):
    question: str
    status: str
    research_plan: list[dict] = Field(default_factory=list)
    research_findings: list[dict] = Field(default_factory=list)
    research_analysis: dict | None = None
    verification: dict | None = None
    requires_human_review: bool = False
    errors: list[str] = Field(default_factory=list)


# ==================== SERVICE INITIALIZATION ====================

@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    """Reuse one RAG service instance across API requests."""
    return RAGService()


@lru_cache(maxsize=1)
def get_research_workflow() -> ResearchWorkflow:
    """Reuse one LangGraph research workflow across API requests."""
    return ResearchWorkflow()


# ==================== HEALTH API ====================

@router.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "environment": settings.environment,
    }


# ==================== DOCUMENT SEARCH API ====================

@router.post("/documents/search", response_model=SearchResponse)
def search_documents(request: SearchRequest) -> SearchResponse:
    documents = load_documents(settings.data_dir)

    if request.retrieval_method == "semantic":
        retriever = SemanticRetriever(documents)
        results = retriever.search(request.query, request.top_k)
        method_name = "Sentence Transformers semantic retrieval"
    else:
        retriever = TfidfRetriever(documents)
        results = retriever.search(request.query, request.top_k)
        method_name = "TF-IDF lexical baseline"

    return SearchResponse(
        query=request.query,
        results=results,
        count=len(results),
        retrieval_method=method_name,
    )


# ==================== RAG ANSWER API ====================

@router.post("/rag/answer", response_model=RAGAnswerResponse)
def answer_question(
    request: RAGAnswerRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> RAGAnswerResponse:

    result = rag_service.answer(
        question=request.question,
        top_k=request.top_k,
    )

    return RAGAnswerResponse(
        question=request.question,
        answer=result["answer"],
        sources=result["sources"],
        source_count=len(result["sources"]),
        verification=result["verification"],
    )


# ==================== AGENTIC RESEARCH API ====================

@router.post(
    "/agentic/research",
    response_model=AgenticResearchResponse,
)
def conduct_agentic_research(
    request: AgenticResearchRequest,
    workflow: ResearchWorkflow = Depends(get_research_workflow),
) -> AgenticResearchResponse:
    """
    Execute the Planner -> Researcher -> Analyst -> Verifier workflow.
    """

    result = workflow.run(request.question)

    return AgenticResearchResponse(
        question=result["question"],
        status=result.get("status", "UNKNOWN"),
        research_plan=result.get("research_plan", []),
        research_findings=result.get("research_findings", []),
        research_analysis=result.get("research_analysis"),
        verification=result.get("verification"),
        requires_human_review=result.get(
            "requires_human_review", False
        ),
        errors=result.get("errors", []),
    )

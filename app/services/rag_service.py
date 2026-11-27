
import re
from functools import lru_cache

from app.services.document_loader import load_documents
from app.services.chunk_semantic_retriever import ChunkSemanticRetriever
from app.services.llm_client import OllamaClient
from app.services.evidence_verifier import EvidenceVerifier
from app.services.query_decomposer import QueryDecomposer


ABSTENTION_RESPONSE = (
    "I cannot answer this based on the available documents."
)


@lru_cache(maxsize=1)
def get_default_retriever():
    """Load documents and build the semantic retriever only once."""
    documents = load_documents("data/sample_docs")
    return ChunkSemanticRetriever(documents)


@lru_cache(maxsize=1)
def get_default_llm():
    """Reuse the configured Ollama client."""
    return OllamaClient()


@lru_cache(maxsize=1)
def get_default_verifier():
    """Reuse the evidence verification service."""
    return EvidenceVerifier()


class RAGService:
    """
    Retrieves evidence using decomposed queries, generates cited
    answers, and verifies factual claims against retrieved evidence.
    """

    SYSTEM_PROMPT = """
You are a precise private markets research assistant.

Your task is to answer the user's research question using only
the retrieved document context.

STRICT RULES:

1. RELEVANCE:
   - Answer only what the user has asked.
   - Address every part of the research question.
   - Include only directly relevant information.
   - Do not add unrelated facts or recommendations.

2. EVIDENCE AND GROUNDING:
   - Use only facts explicitly supported by retrieved evidence.
   - Never invent facts, figures, financial ratios, dates,
     company details, or conclusions.
   - Do not make assumptions or draw unsupported inferences.
   - Distinguish documented facts from missing information.
   - Do not treat related information as proof of another fact.

3. CITATIONS:
   - Every factual claim must contain a source citation.
   - Place citations immediately after the supported claim.
   - Use only source IDs explicitly supplied in the context.
   - Never invent source IDs.
   - Never cite a source unless its content supports the claim.
   - Every material assertion in a sentence must be supported.
   - If a sentence contains multiple claims, cite the sources
     that support each respective claim.

4. MISSING INFORMATION:
   - Do not invent missing financial figures.
   - Do not state that information is absent from the complete
     document collection merely because it is absent from
     a retrieved passage.
   - A retrieved passage not mentioning a financial ratio
     does not prove that the ratio is unavailable.
   - Do not make unsupported negative claims such as
     "the company has not disclosed its revenue."
   - If evidence is insufficient for a requested detail,
     explicitly communicate that the retrieved evidence
     does not establish the detail.
   - Do not attach a citation to a missing-information
     statement unless the cited source explicitly supports
     that statement.

5. ANSWER QUALITY:
   - Write clear, concise, professional sentences.
   - Use logical paragraphs or bullet points.
   - Avoid repetition and incomplete sentences.
   - Do not include unsupported explanations.
   - Do not mention internal retrieval or verification processes.

6. INSUFFICIENT EVIDENCE:
   - If no meaningful part of the question can be answered
     from the available context, respond with exactly:
     "I cannot answer this based on the available documents."
   - If some parts are supported and others are not,
     answer only the supported parts and clearly identify
     which requested details cannot be established.
   - Do not invent citations to make an incomplete answer
     appear fully supported.

Return only the answer.
"""

    def __init__(
        self,
        retriever=None,
        llm=None,
        verifier=None,
        query_decomposer=None,
    ):
        self._retriever = retriever
        self._llm = llm
        self._verifier = verifier
        self._query_decomposer = query_decomposer

    @property
    def retriever(self):
        if self._retriever is None:
            self._retriever = get_default_retriever()
        return self._retriever

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_default_llm()
        return self._llm

    @property
    def verifier(self):
        if self._verifier is None:
            self._verifier = get_default_verifier()
        return self._verifier

    @property
    def query_decomposer(self):
        if self._query_decomposer is None:
            self._query_decomposer = QueryDecomposer()
        return self._query_decomposer

    @staticmethod
    def _split_claims(answer: str) -> list[str]:
        """Split an answer into sentence-level claims while preserving citations."""

        if not isinstance(answer, str) or not answer.strip():
            return []

        # Split on paragraph boundaries first.
        paragraphs = re.split(r"\n+", answer.strip())

        claims = []

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Split sentences without separating citations
            # from the sentence they support.
            sentences = re.split(
                r"(?<=[.!?])\s+(?=(?:\[S\d+(?:,\s*S\d+)*\]\s*)?[A-Z])",
                paragraph,
            )

            claims.extend(
                sentence.strip()
                for sentence in sentences
                if sentence.strip()
            )

        return claims

    @staticmethod
    def _extract_citations(claim: str) -> list[str]:
        """Extract unique source IDs from a claim."""

        return list(
            dict.fromkeys(
                re.findall(r"\[(S\d+)\]", claim)
            )
        )

    @staticmethod
    def _abstention_result() -> dict:
        """Return a normalized abstention response."""

        return {
            "answer": ABSTENTION_RESPONSE,
            "sources": [],
            "verification": {
                "status": "NOT_VERIFIED",
                "claim_count": 0,
                "supported_count": 0,
                "unsupported_count": 0,
                "uncertain_count": 0,
                "claims": [],
            },
        }

    def _retrieve_evidence(
        self,
        question: str,
        top_k: int,
    ) -> list[dict]:
        """
        Decompose the research question, retrieve evidence
        independently for each query, and remove duplicate chunks.
        """

        queries = self.query_decomposer.decompose(question)

        retrieved_chunks = []
        seen_chunk_ids = set()

        for query in queries:
            query_results = self.retriever.search(
                query=query,
                top_k=top_k,
            )

            for chunk in query_results:
                chunk_id = chunk["chunk_id"]

                if chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(chunk_id)
                    retrieved_chunks.append(chunk)

        return retrieved_chunks

    def _verify_answer(
        self,
        answer: str,
        source_map: dict,
    ) -> dict:
        """Verify each sentence against its cited evidence."""

        claims = self._split_claims(answer)
        claim_results = []

        for claim in claims:
            cited_ids = self._extract_citations(claim)

            if not cited_ids:
                claim_results.append({
                    "claim": claim,
                    "citations": [],
                    "verdict": "UNCERTAIN",
                    "reason": (
                        "The claim does not contain a source citation."
                    ),
                })
                continue

            invalid_ids = [
                source_id
                for source_id in cited_ids
                if source_id not in source_map
            ]

            if invalid_ids:
                claim_results.append({
                    "claim": claim,
                    "citations": cited_ids,
                    "verdict": "UNSUPPORTED",
                    "reason": (
                        "The claim references an unavailable source ID."
                    ),
                })
                continue

            evidence_parts = [
                source_map[source_id]["snippet"]
                for source_id in cited_ids
            ]

            evidence = "\n\n".join(evidence_parts)

            clean_claim = re.sub(
                r"\[S\d+\]",
                "",
                claim,
            ).strip()

            try:
                verification = self.verifier.verify_claim(
                    claim=clean_claim,
                    evidence=evidence,
                )

                verdict = verification.get("verdict")
                reason = verification.get("reason")

                if verdict not in EvidenceVerifier.VALID_VERDICTS:
                    raise ValueError(
                        "Verifier returned an invalid verdict."
                    )

                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(
                        "Verifier returned an invalid reason."
                    )

            except Exception:
                verdict = "UNCERTAIN"
                reason = (
                    "Evidence verification could not be completed."
                )

            claim_results.append({
                "claim": claim,
                "citations": cited_ids,
                "verdict": verdict,
                "reason": reason.strip(),
            })

        verdicts = [
            result["verdict"]
            for result in claim_results
        ]

        if verdicts and all(v == "SUPPORTED" for v in verdicts):
            overall_status = "VERIFIED"
        elif any(v == "UNSUPPORTED" for v in verdicts):
            overall_status = "REQUIRES_REVIEW"
        else:
            overall_status = "UNCERTAIN"

        return {
            "status": overall_status,
            "claim_count": len(claim_results),
            "supported_count": verdicts.count("SUPPORTED"),
            "unsupported_count": verdicts.count("UNSUPPORTED"),
            "uncertain_count": verdicts.count("UNCERTAIN"),
            "claims": claim_results,
        }

    def answer(self, question: str, top_k: int = 3) -> dict:
        """Generate an evidence-grounded answer with citations."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be at least 1.")

        retrieved_chunks = self._retrieve_evidence(
            question=question,
            top_k=top_k,
        )

        if not retrieved_chunks:
            return self._abstention_result()

        source_map = {}
        context_parts = []

        for index, chunk in enumerate(retrieved_chunks, start=1):
            source_id = f"S{index}"

            source_map[source_id] = {
                "source_id": source_id,
                "doc_id": chunk["doc_id"],
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "score": chunk["score"],
                "snippet": chunk["snippet"],
            }

            context_parts.append(
                f"[{source_id}]\n"
                f"Document: {chunk['title']}\n"
                f"Document ID: {chunk['doc_id']}\n"
                f"Chunk ID: {chunk['chunk_id']}\n"
                f"Content: {chunk['snippet']}"
            )

        context = "\n\n".join(context_parts)

        prompt = f"""
Retrieved evidence:

{context}

Research question:
{question}

Instructions:

1. ANSWER COMPLETENESS:
   - Address every part of the research question.
   - Separate supported facts from details that cannot
     be established using the retrieved evidence.
   - Do not ignore an important part of the question.

2. EVIDENCE:
   - Use only information directly supported by the context.
   - Do not invent figures, financial ratios, revenue values,
     company names, dates, or financial conclusions.
   - Do not infer a missing fact from a related fact.
   - Do not introduce unrelated information from other documents.

3. CITATIONS:
   - Every factual statement must have a valid citation.
   - Use only the source IDs listed in the retrieved evidence.
   - Put citations immediately after supported statements.
   - Do not invent citations.
   - Do not cite a source merely because it discusses
     a related financial topic.

4. MISSING FINANCIAL INFORMATION:
   - If an exact debt-to-equity ratio is not established
     by the retrieved evidence, do not invent a ratio.
   - If audited revenue is not established by the retrieved
     evidence, do not invent a revenue figure.
   - Do not claim that a figure is absent from all documents
     unless the evidence explicitly establishes this.
   - You may explain that the retrieved evidence does not
     establish the requested detail.
   - Do not attach an unrelated citation to that explanation.
   - Do not label a missing figure as zero.

5. ANSWER FORMAT:
   - Use concise paragraphs or bullet points.
   - Write complete sentences.
   - Avoid repetitive explanations.
   - Keep each factual claim separate where practical.
   - Use citations only for claims supported by those sources.

6. ABSTENTION:
   - If no meaningful part of the question can be answered,
     return exactly:
     "{ABSTENTION_RESPONSE}"
   - If some parts are answerable, provide those supported
     details and identify the remaining information as
     not established by the retrieved evidence.
   - Never fabricate information to complete an answer.

Return only the answer.
"""

        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        if not isinstance(answer, str):
            raise RuntimeError("The LLM returned a non-text response.")

        answer = answer.strip()

        if not answer:
            raise RuntimeError("The LLM returned an empty answer.")

        # Normalize abstention responses, including responses
        # where the LLM adds an explanation after the standard sentence.
        if answer.startswith(ABSTENTION_RESPONSE):
            return self._abstention_result()

        verification = self._verify_answer(
            answer=answer,
            source_map=source_map,
        )

        cited_ids = list(
            dict.fromkeys(
                source_id
                for claim in verification["claims"]
                for source_id in claim["citations"]
                if source_id in source_map
            )
        )

        cited_sources = [
            {
                key: value
                for key, value in source_map[source_id].items()
                if key != "snippet"
            }
            for source_id in cited_ids
        ]

        return {
            "answer": answer,
            "sources": cited_sources,
            "verification": verification,
        }

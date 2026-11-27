
import re
from functools import lru_cache

from app.services.document_loader import load_documents
from app.services.chunk_semantic_retriever import ChunkSemanticRetriever
from app.services.llm_client import OllamaClient
from app.services.evidence_verifier import EvidenceVerifier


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
    Retrieves evidence, generates cited answers, and verifies
    factual claims against their cited document chunks.
    """

    SYSTEM_PROMPT = """
You are a private markets research assistant.

Answer questions using only the provided document context.

STRICT RULES:

1. Do not invent facts, figures, events, or source references.
2. Every factual claim must include a citation such as [S1].
3. Only cite source IDs explicitly provided in the context.
4. Do not cite a source unless its content supports the claim.
5. If the context does not contain sufficient evidence, respond with
   exactly this sentence and nothing else:
   "I cannot answer this based on the available documents."
6. Distinguish documented facts from assumptions.
7. Be clear, concise, and factual.
8. Never invent document titles or source IDs.
"""

    def __init__(self, retriever=None, llm=None, verifier=None):
        self._retriever = retriever
        self._llm = llm
        self._verifier = verifier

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

    @staticmethod
    def _split_claims(answer: str) -> list[str]:
        """
        Split an answer into sentence-level claims without
        separating trailing citation markers from sentences.
        """
        sentences = re.split(
            r"(?<=[.!?])\s+(?!\[S\d+\])",
            answer.strip(),
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    @staticmethod
    def _extract_citations(claim: str) -> list[str]:
        """Extract unique source IDs from a claim."""
        return list(
            dict.fromkeys(
                re.findall(r"\[(S\d+)\]", claim)
            )
        )

    def _verify_answer(
        self,
        answer: str,
        source_map: dict,
    ) -> dict:
        """
        Verify each sentence against the evidence identified
        by its citations.
        """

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

            evidence_parts = []

            for source_id in cited_ids:
                evidence_parts.append(
                    source_map[source_id]["snippet"]
                )

            evidence = "\n\n".join(evidence_parts)

            # Remove citation markers before checking the claim.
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
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        retrieved_chunks = self.retriever.search(
            query=question,
            top_k=top_k,
        )

        if not retrieved_chunks:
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
- Answer using only the retrieved evidence.
- Include source citations such as [S1] after every factual claim.
- Use only the source IDs provided above.
- If the evidence is insufficient, return exactly:
  "I cannot answer this based on the available documents."
- Do not add explanations after the abstention sentence.
"""

        answer = self.llm.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        answer = answer.strip()

        if not answer:
            raise RuntimeError("The LLM returned an empty answer.")

        if answer.startswith(ABSTENTION_RESPONSE):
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

        # Verify every factual sentence against its cited evidence.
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

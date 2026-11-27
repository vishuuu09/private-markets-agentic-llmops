
import json

from app.services.llm_client import OllamaClient


class AnalystAgent:
    """
    Synthesizes retrieved private-markets evidence
    into a structured research analysis.
    """

    SYSTEM_PROMPT = """
You are a research analyst for a private-markets
investment intelligence platform.

Analyze only the supplied research tasks and evidence.

Rules:
1. Never invent facts, figures, companies, or events.
2. Every finding must be supported by supplied evidence.
3. Cite exact doc_id and chunk_id values.
4. Identify information gaps explicitly.
5. Distinguish documented facts from interpretations.
6. Do not make investment recommendations.
7. Return valid JSON only. No Markdown.

Required JSON structure:
{
    "summary": "Concise evidence-based summary",
    "findings": [
        {
            "claim": "Evidence-supported finding",
            "evidence": [
                {
                    "doc_id": "document_id",
                    "chunk_id": "chunk_id"
                }
            ],
            "interpretation": "Fact or cautious interpretation"
        }
    ],
    "evidence_gaps": [
        "Information that could not be established"
    ]
}
"""

    def __init__(self, llm=None):
        self.llm = llm or OllamaClient()

    def analyze(self, research_findings: list[dict]) -> dict:
        """Analyze compact evidence and validate all source references."""

        if not isinstance(research_findings, list) or not research_findings:
            raise ValueError("Research findings cannot be empty.")

        evidence_catalog = {}
        research_tasks = []

        for finding in research_findings:
            if not isinstance(finding, dict):
                raise ValueError("Each research finding must be an object.")

            evidence_items = finding.get("evidence", [])

            if not isinstance(evidence_items, list):
                raise ValueError("Evidence must be a list.")

            task_evidence = []

            for item in evidence_items:
                if not isinstance(item, dict):
                    raise ValueError("Each evidence item must be an object.")

                doc_id = item.get("doc_id")
                chunk_id = item.get("chunk_id")
                snippet = item.get("snippet")

                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError("Evidence document ID is invalid.")

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise ValueError("Evidence chunk ID is invalid.")

                if not isinstance(snippet, str) or not snippet.strip():
                    raise ValueError("Evidence snippet is invalid.")

                key = (doc_id, chunk_id)

                evidence_catalog[key] = {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "title": item.get("title"),
                    "snippet": snippet,
                }

                if key not in task_evidence:
                    task_evidence.append(key)

            research_tasks.append({
                "task_id": finding.get("task_id"),
                "query": finding.get("query", ""),
                "status": finding.get("status", ""),
                "evidence": [
                    {
                        "doc_id": evidence_catalog[key]["doc_id"],
                        "chunk_id": evidence_catalog[key]["chunk_id"],
                    }
                    for key in task_evidence
                ],
            })

        if not evidence_catalog:
            raise ValueError("No supporting evidence is available for analysis.")

        # Send each unique evidence snippet only once.
        compact_input = {
            "research_tasks": research_tasks,
            "evidence": list(evidence_catalog.values()),
        }

        prompt = (
            "Analyze the following research tasks using the supplied evidence.\n"
            "Do not use outside knowledge.\n"
            "Return the required JSON object.\n\n"
            + json.dumps(compact_input, separators=(",", ":"), ensure_ascii=False)
        )

        raw_response = self.llm.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        try:
            result = json.loads(raw_response.strip())
        except (json.JSONDecodeError, AttributeError) as exc:
            raise ValueError(
                "Analyst returned an invalid JSON response."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Analyst response must be a JSON object.")

        summary = result.get("summary")
        findings = result.get("findings")
        evidence_gaps = result.get("evidence_gaps")

        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Analyst returned an invalid summary.")

        if not isinstance(findings, list):
            raise ValueError("Analyst findings must be a list.")

        if not isinstance(evidence_gaps, list) or not all(
            isinstance(gap, str) and gap.strip()
            for gap in evidence_gaps
        ):
            raise ValueError("Analyst evidence gaps must be non-empty strings.")

        validated_findings = []

        for finding in findings:
            if not isinstance(finding, dict):
                raise ValueError("Each analyst finding must be an object.")

            claim = finding.get("claim")
            references = finding.get("evidence")
            interpretation = finding.get("interpretation")

            if not isinstance(claim, str) or not claim.strip():
                raise ValueError("Analyst finding has an invalid claim.")

            if not isinstance(references, list) or not references:
                raise ValueError(
                    "Every analyst finding must cite supporting evidence."
                )

            if not isinstance(interpretation, str) or not interpretation.strip():
                raise ValueError(
                    "Analyst finding has an invalid interpretation."
                )

            validated_references = []

            for reference in references:
                if not isinstance(reference, dict):
                    raise ValueError("Evidence reference must be an object.")

                key = (
                    reference.get("doc_id"),
                    reference.get("chunk_id"),
                )

                if key not in evidence_catalog:
                    raise ValueError(
                        "Analyst referenced evidence that was not retrieved."
                    )

                validated_references.append(evidence_catalog[key])

            validated_findings.append({
                "claim": claim.strip(),
                "evidence": validated_references,
                "interpretation": interpretation.strip(),
            })

        return {
            "summary": summary.strip(),
            "findings": validated_findings,
            "evidence_gaps": [
                gap.strip() for gap in evidence_gaps
            ],
        }

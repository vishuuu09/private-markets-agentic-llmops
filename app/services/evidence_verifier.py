
import json

from app.services.llm_client import OllamaClient


class EvidenceVerifier:
    """
    Independently assesses whether claims are supported
    by their cited evidence.

    LLM verification is an assessment, not formal proof
    of factual correctness.
    """

    VALID_VERDICTS = {
        "SUPPORTED",
        "UNSUPPORTED",
        "UNCERTAIN",
    }

    SYSTEM_PROMPT = """
You are an independent evidence verification system.

Verify each claim using only its assigned evidence.

Rules:

1. Never use outside knowledge.
2. Never assume missing facts.
3. SUPPORTED means the evidence directly supports
   every material part of the complete claim.
4. UNSUPPORTED means the evidence contradicts the claim
   or explicitly establishes that a material part is false.
5. UNCERTAIN means the evidence is ambiguous, incomplete,
   or insufficient to establish the complete claim.
6. Do not treat related financial information as direct
   evidence for an unrelated claim.
7. Do not treat document titles as evidence.
8. Evaluate every claim independently.
9. Never transfer evidence between claims.
10. A claim containing multiple assertions must have
    evidence supporting all material assertions.
11. Do not assume that a fact is absent from the complete
    document collection merely because it is absent from
    the supplied evidence snippets.
12. When a claim says information is unavailable, missing,
    not specified, or not disclosed, require explicit
    evidence establishing that absence.
13. If the supplied evidence does not establish whether
    information exists elsewhere, mark the claim UNCERTAIN.
14. Return valid JSON only. No Markdown.

Required response:
{
    "results": [
        {
            "finding_id": 1,
            "verdict": "SUPPORTED",
            "reason": "Specific explanation based on evidence."
        }
    ]
}
"""

    SINGLE_CLAIM_SYSTEM_PROMPT = """
You are an independent evidence verification system.

Your task is to determine whether the supplied evidence
supports the supplied claim.

Use only the supplied evidence.
Never use outside knowledge.

VERDICT DEFINITIONS:

1. SUPPORTED:
   The evidence directly establishes every material part
   of the complete claim.

   A reasonable paraphrase or summary is acceptable.
   Exact wording is not required.

2. UNSUPPORTED:
   The evidence explicitly contradicts the claim or
   establishes that a material assertion is false.

3. UNCERTAIN:
   The evidence is incomplete, ambiguous, or insufficient
   to establish the complete claim.

CRITICAL RULES FOR NEGATIVE CLAIMS:

1. Claims such as:
   - "The exact ratio is not specified."
   - "The revenue figure is unavailable."
   - "No financial data exists."
   - "The company has not disclosed its revenue."

   Are claims about the absence of information.

2. Do not mark these claims SUPPORTED merely because
   the supplied evidence snippet does not mention the
   requested information.

3. Absence from one retrieved snippet does not prove
   absence from the entire document collection.

4. Mark a negative claim SUPPORTED only when the supplied
   evidence explicitly establishes that the information
   is unavailable, absent, or not disclosed within
   a clearly defined scope.

5. If the evidence does not establish whether the
   information exists elsewhere, mark the claim UNCERTAIN.

6. Do not infer that a financial ratio is unavailable
   simply because a related risk, such as covenant breaches,
   is mentioned.

COMPLETE-CLAIM RULES:

1. Evaluate every material assertion in the claim.
2. If a sentence contains multiple assertions, all must
   be supported for the verdict to be SUPPORTED.
3. Related evidence is not necessarily supporting evidence.
4. Do not accept a claim just because it discusses
   the same financial topic as the evidence.
5. Do not ignore unsupported details in a sentence.

ADDITIONAL RULES:

- Never use outside knowledge.
- Never invent facts or figures.
- Never use document titles as evidence.
- Do not demand identical wording.
- Accept accurate paraphrases.
- Be conservative when evidence is incomplete.

Return valid JSON only. No Markdown.

Required response:
{
    "verdict": "SUPPORTED",
    "reason": "The evidence directly supports the complete claim."
}
"""

    def __init__(self, llm=None):
        self.llm = llm or OllamaClient()

    @staticmethod
    def _uncertain(reason):
        return {
            "verdict": "UNCERTAIN",
            "reason": reason,
        }

    @classmethod
    def _parse_verdict(cls, result):
        if not isinstance(result, dict):
            return cls._uncertain(
                "Verifier response was not a JSON object."
            )

        verdict = result.get("verdict")
        reason = result.get("reason")

        if (
            not isinstance(verdict, str)
            or verdict not in cls.VALID_VERDICTS
        ):
            return cls._uncertain(
                "Verifier returned an invalid verdict."
            )

        if not isinstance(reason, str) or not reason.strip():
            return cls._uncertain(
                "Verifier did not provide a valid explanation."
            )

        return {
            "verdict": verdict,
            "reason": reason.strip(),
        }

    def verify_claim(self, claim: str, evidence: str) -> dict:
        """Verify one complete claim against its evidence."""

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Evidence cannot be empty.")

        prompt = f"""
Claim:
{claim}

Evidence:
{evidence}

Verification instructions:

1. Evaluate the complete claim.
2. Check every material assertion.
3. Determine whether the evidence directly establishes
   the complete claim.
4. Pay special attention to statements claiming that
   information is missing, unavailable, or not specified.
5. Do not interpret absence from this evidence passage
   as proof of absence from the complete document collection.
6. If the evidence cannot establish the claim, use UNCERTAIN.
7. Explain the verdict using the supplied evidence only.

Return exactly one JSON object containing:
- verdict
- reason
"""

        try:
            raw_response = self.llm.generate(
                prompt=prompt,
                system_prompt=self.SINGLE_CLAIM_SYSTEM_PROMPT,
            )

            if not isinstance(raw_response, str):
                return self._uncertain(
                    "Verifier returned a non-text response."
                )

            result = json.loads(raw_response.strip())

        except (json.JSONDecodeError, AttributeError):
            return self._uncertain(
                "The verifier returned an invalid JSON response."
            )

        except Exception:
            return self._uncertain(
                "Evidence verification could not be completed."
            )

        return self._parse_verdict(result)

    def verify_findings(self, findings: list[dict]) -> dict:
        """
        Verify multiple analyst findings in one LLM call.

        Each finding is evaluated only against its own
        assigned evidence passages.
        """

        if not isinstance(findings, list) or not findings:
            raise ValueError("Findings cannot be empty.")

        verification_input = []

        for index, finding in enumerate(findings, start=1):
            if not isinstance(finding, dict):
                raise ValueError(
                    "Each finding must be an object."
                )

            claim = finding.get("claim")
            evidence = finding.get("evidence")

            if not isinstance(claim, str) or not claim.strip():
                raise ValueError(
                    "Finding contains an invalid claim."
                )

            if not isinstance(evidence, list) or not evidence:
                raise ValueError(
                    "Every finding must contain evidence."
                )

            evidence_items = []

            for item in evidence:
                if not isinstance(item, dict):
                    raise ValueError(
                        "Evidence reference must be an object."
                    )

                doc_id = item.get("doc_id")
                chunk_id = item.get("chunk_id")
                snippet = item.get("snippet")

                if not isinstance(doc_id, str) or not doc_id.strip():
                    raise ValueError("Invalid evidence document ID.")

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise ValueError("Invalid evidence chunk ID.")

                if not isinstance(snippet, str) or not snippet.strip():
                    raise ValueError("Invalid evidence snippet.")

                evidence_items.append({
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                    "snippet": snippet,
                })

            verification_input.append({
                "finding_id": index,
                "claim": claim.strip(),
                "evidence": evidence_items,
            })

        prompt = (
            "Verify every finding independently using only "
            "its assigned evidence.\n"
            "Return exactly one result for every finding_id.\n"
            "Do not omit findings or invent IDs.\n"
            "Evaluate every material assertion in each claim.\n"
            "Related evidence is not sufficient by itself.\n"
            "Do not treat missing information in a snippet "
            "as proof that it is absent from the complete "
            "document collection.\n"
            "Claims about unavailable or undisclosed information "
            "require explicit supporting evidence.\n"
            "If evidence is insufficient, return UNCERTAIN.\n\n"
            + json.dumps(
                verification_input,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        )

        try:
            raw_response = self.llm.generate(
                prompt=prompt,
                system_prompt=self.SYSTEM_PROMPT,
            )

            if not isinstance(raw_response, str):
                return self._batch_uncertain(
                    findings,
                    "Verifier returned a non-text response."
                )

            result = json.loads(raw_response.strip())

        except (json.JSONDecodeError, AttributeError):
            return self._batch_uncertain(
                findings,
                "Verifier returned invalid JSON."
            )

        except Exception:
            return self._batch_uncertain(
                findings,
                "Evidence verification could not be completed."
            )

        if not isinstance(result, dict):
            return self._batch_uncertain(
                findings,
                "Verifier response was not a JSON object."
            )

        results = result.get("results")

        if not isinstance(results, list):
            return self._batch_uncertain(
                findings,
                "Verifier response did not contain a results list."
            )

        expected_ids = set(range(1, len(findings) + 1))
        received = {}

        for item in results:
            if not isinstance(item, dict):
                continue

            finding_id = item.get("finding_id")

            if (
                isinstance(finding_id, int)
                and not isinstance(finding_id, bool)
                and finding_id in expected_ids
                and finding_id not in received
            ):
                received[finding_id] = self._parse_verdict(item)

        verified_results = []

        for finding_id, finding in enumerate(findings, start=1):
            verification = received.get(
                finding_id,
                self._uncertain(
                    "Verifier omitted or duplicated this finding."
                ),
            )

            verified_results.append({
                "finding_id": finding_id,
                "claim": finding["claim"],
                **verification,
            })

        verdicts = [
            item["verdict"]
            for item in verified_results
        ]

        if all(v == "SUPPORTED" for v in verdicts):
            overall_status = "VERIFIED"
        elif "UNSUPPORTED" in verdicts:
            overall_status = "REQUIRES_REVIEW"
        else:
            overall_status = "UNCERTAIN"

        return {
            "status": overall_status,
            "finding_count": len(verified_results),
            "supported_count": verdicts.count("SUPPORTED"),
            "unsupported_count": verdicts.count("UNSUPPORTED"),
            "uncertain_count": verdicts.count("UNCERTAIN"),
            "results": verified_results,
        }

    def _batch_uncertain(self, findings, reason):
        """Fail closed when batch verification cannot be trusted."""

        results = [
            {
                "finding_id": index,
                "claim": finding["claim"],
                **self._uncertain(reason),
            }
            for index, finding in enumerate(findings, start=1)
        ]

        return {
            "status": "UNCERTAIN",
            "finding_count": len(results),
            "supported_count": 0,
            "unsupported_count": 0,
            "uncertain_count": len(results),
            "results": results,
        }

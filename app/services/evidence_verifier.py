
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
   the complete claim.
4. UNSUPPORTED means the evidence does not establish
   the claim or contradicts it.
5. UNCERTAIN means the evidence is ambiguous.
6. Do not treat related financial information as
   direct evidence for an unrelated claim.
7. Do not treat document titles as evidence.
8. Evaluate every claim independently.
9. Never transfer evidence between claims.
10. Return valid JSON only. No Markdown.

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

        if verdict not in cls.VALID_VERDICTS:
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
        """Verify one claim against one evidence passage."""

        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError("Evidence cannot be empty.")

        prompt = f"""
Claim:
{claim}

Evidence:
{evidence}

Evaluate whether the evidence directly supports the claim.

Return only the required JSON object.
"""

        raw_response = self.llm.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        try:
            result = json.loads(raw_response.strip())
        except (json.JSONDecodeError, AttributeError):
            return self._uncertain(
                "The verifier returned an invalid JSON response."
            )

        return self._parse_verdict(result)

    def verify_findings(self, findings: list[dict]) -> dict:
        """
        Verify multiple analyst findings in one LLM call.

        Each finding is evaluated only against its own
        cited evidence passages.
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
            "Do not omit findings or invent IDs.\n\n"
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

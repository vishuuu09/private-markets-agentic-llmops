

import re


class QueryDecomposer:
    """Split simple multi-part research questions into focused queries."""

    CONNECTORS = (
        r"\band\b",
        r"\balso\b",
        r"\bas well as\b",
    )

    def decompose(self, question: str) -> list[str]:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        question = re.sub(r"\s+", " ", question).strip()

        # Split only when a second explicit question phrase is present.
        pattern = (
            r",?\s+(?:and|also|as well as)\s+"
            r"(?=(?:what|which|how|why|when|where|who)\b)"
        )

        parts = re.split(pattern, question, flags=re.IGNORECASE)

        queries = []

        for part in parts:
            cleaned = part.strip(" ,?.")
            if cleaned and cleaned.lower() not in {
                query.lower() for query in queries
            }:
                queries.append(cleaned)

        return queries or [question]

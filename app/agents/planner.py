
import json

from app.services.llm_client import OllamaClient


class PlannerAgent:
    """
    Converts a private-markets research question into
    a structured sequence of research tasks.
    """

    SYSTEM_PROMPT = """
You are a research planning agent for a private-markets
investment intelligence platform.

Your job is to break a user's research question into
small, specific and actionable research tasks.

Rules:
1. Identify what information the question requires.
2. Create between 1 and 5 research tasks.
3. Each task must be specific and independently actionable.
4. Do not answer the research question.
5. Do not invent facts or findings.
6. Return valid JSON only.
7. Do not use Markdown code fences.

Required JSON format:
{
    "tasks": [
        {
            "task_id": 1,
            "description": "Identify the required financial evidence",
            "objective": "Determine which financial records are needed"
        }
    ]
}
"""

    def __init__(self, llm=None):
        self.llm = llm or OllamaClient()

    def plan(self, question: str) -> list[dict]:
        """
        Generate and validate a structured research plan.
        """

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Research question cannot be empty.")

        prompt = f"""
Research question:
{question.strip()}

Create a structured research plan for this question.

Return only the required JSON object.
"""

        raw_response = self.llm.generate(
            prompt=prompt,
            system_prompt=self.SYSTEM_PROMPT,
        )

        try:
            result = json.loads(raw_response.strip())
        except (json.JSONDecodeError, AttributeError) as exc:
            raise ValueError(
                "Planner returned an invalid JSON response."
            ) from exc

        if not isinstance(result, dict):
            raise ValueError("Planner response must be a JSON object.")

        tasks = result.get("tasks")

        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Planner must return at least one task.")

        if len(tasks) > 5:
            raise ValueError("Planner returned more than five tasks.")

        validated_tasks = []

        for index, task in enumerate(tasks, start=1):
            if not isinstance(task, dict):
                raise ValueError("Each research task must be an object.")

            description = task.get("description")
            objective = task.get("objective")

            if not isinstance(description, str) or not description.strip():
                raise ValueError(
                    f"Task {index} has an invalid description."
                )

            if not isinstance(objective, str) or not objective.strip():
                raise ValueError(
                    f"Task {index} has an invalid objective."
                )

            validated_tasks.append({
                "task_id": index,
                "description": description.strip(),
                "objective": objective.strip(),
            })

        return validated_tasks

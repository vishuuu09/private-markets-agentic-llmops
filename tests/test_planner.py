
import json
import pytest

from app.agents.planner import PlannerAgent


class FakeLLM:
    def __init__(self, response):
        self.response = response
        self.last_prompt = None

    def generate(self, prompt, system_prompt=None):
        self.last_prompt = prompt
        return self.response


def valid_response():
    return json.dumps({
        "tasks": [
            {
                "task_id": 1,
                "description": "Review reported revenue",
                "objective": "Identify the financial records needed."
            },
            {
                "task_id": 2,
                "description": "Review revenue recognition",
                "objective": "Identify accounting policy risks."
            }
        ]
    })


def test_planner_generates_structured_tasks():
    llm = FakeLLM(valid_response())
    planner = PlannerAgent(llm=llm)

    tasks = planner.plan(
        "How should investors evaluate revenue quality?"
    )

    assert len(tasks) == 2
    assert tasks[0]["task_id"] == 1
    assert tasks[0]["description"] == "Review reported revenue"
    assert "revenue quality" in llm.last_prompt


def test_planner_rejects_empty_question():
    planner = PlannerAgent(llm=FakeLLM(valid_response()))

    with pytest.raises(
        ValueError,
        match="Research question cannot be empty"
    ):
        planner.plan("   ")


def test_planner_rejects_invalid_json():
    planner = PlannerAgent(
        llm=FakeLLM("This is not valid JSON")
    )

    with pytest.raises(
        ValueError,
        match="invalid JSON"
    ):
        planner.plan("Evaluate revenue quality")


def test_planner_rejects_empty_task_list():
    response = json.dumps({"tasks": []})
    planner = PlannerAgent(llm=FakeLLM(response))

    with pytest.raises(
        ValueError,
        match="at least one task"
    ):
        planner.plan("Evaluate revenue quality")


def test_planner_rejects_more_than_five_tasks():
    response = json.dumps({
        "tasks": [
            {
                "description": f"Task {i}",
                "objective": f"Objective {i}"
            }
            for i in range(6)
        ]
    })

    planner = PlannerAgent(llm=FakeLLM(response))

    with pytest.raises(
        ValueError,
        match="more than five tasks"
    ):
        planner.plan("Evaluate revenue quality")


def test_planner_rejects_invalid_task_description():
    response = json.dumps({
        "tasks": [
            {
                "description": "",
                "objective": "Review financial records"
            }
        ]
    })

    planner = PlannerAgent(llm=FakeLLM(response))

    with pytest.raises(
        ValueError,
        match="invalid description"
    ):
        planner.plan("Evaluate revenue quality")


def test_planner_rejects_invalid_task_objective():
    response = json.dumps({
        "tasks": [
            {
                "description": "Review financial records",
                "objective": ""
            }
        ]
    })

    planner = PlannerAgent(llm=FakeLLM(response))

    with pytest.raises(
        ValueError,
        match="invalid objective"
    ):
        planner.plan("Evaluate revenue quality")

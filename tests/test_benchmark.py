import json
from pathlib import Path

from harness.validators import validate

TASKS_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "tasks.json"

EXPECTED_CATEGORIES = {
    "factual_qa",
    "arithmetic",
    "code_generation",
    "summarization",
    "instruction_following",
}


def load_tasks():
    with open(TASKS_PATH, encoding="utf-8") as handle:
        return json.load(handle)["tasks"]


def test_at_least_50_tasks():
    tasks = load_tasks()
    assert len(tasks) >= 50


def test_all_categories_present():
    categories = {task["category"] for task in load_tasks()}
    assert EXPECTED_CATEGORIES <= categories


def test_task_ids_unique_and_prompts_unique():
    tasks = load_tasks()
    assert len({task["id"] for task in tasks}) == len(tasks)
    assert len({task["prompt"] for task in tasks}) == len(tasks)


def test_reference_answers_pass_their_own_validators():
    for task in load_tasks():
        result = validate(task["reference"], task["validator"])
        assert result.passed, f"{task['id']} reference fails validation: {result.errors}"

import json
from pathlib import Path

from harness.validators import validate

PUBLIC_PATH = Path(__file__).resolve().parent.parent / "benchmark" / "tasks_public.json"


def load_payload():
    with open(PUBLIC_PATH, encoding="utf-8") as handle:
        return json.load(handle)


def test_public_file_records_its_source():
    payload = load_payload()
    source = payload["source"]
    assert "GSM8K" in source["dataset"]
    assert source["url"].startswith("https://")


def test_public_file_has_40_tasks():
    assert len(load_payload()["tasks"]) == 40


def test_public_task_ids_and_prompts_unique():
    tasks = load_payload()["tasks"]
    assert len({task["id"] for task in tasks}) == len(tasks)
    assert len({task["prompt"] for task in tasks}) == len(tasks)


def test_public_references_are_exact_numbers_passing_validation():
    for task in load_payload()["tasks"]:
        float(task["reference"])  # reference must be a bare number
        result = validate(task["reference"], task["validator"])
        assert result.passed, f"{task['id']} reference fails validation: {result.errors}"
        check = task["validator"]["checks"][0]
        assert check["type"] == "numeric"
        assert check["tolerance"] == 0

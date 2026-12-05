from harness.compare import comparison_rows, format_comparison, run_label


def make_run(provider, model, mock, baseline, harness):
    return {
        "provider": provider,
        "model": model,
        "mock": mock,
        "task_count": 50,
        "similarity_backend": "sentence-transformers",
        "modes": {
            "baseline": {"metrics": baseline},
            "harness": {"metrics": harness},
        },
    }


def metrics(success, total, recovered=0, initial=0, retries=0.0):
    return {
        "total_tasks": total,
        "success_count": success,
        "success_rate": success / total if total else 0.0,
        "recovered_count": recovered,
        "initial_failures": initial,
        "avg_retries": retries,
    }


RUN_A = make_run(
    "groq", "openai/gpt-oss-20b", False,
    metrics(47, 50), metrics(50, 50, recovered=4, initial=4, retries=0.14),
)
RUN_B = make_run(
    "groq", "openai/gpt-oss-120b", False,
    metrics(45, 50), metrics(49, 50, recovered=4, initial=5, retries=0.22),
)


def test_run_label_includes_provider_model_and_mock_flag():
    assert run_label(RUN_A) == "groq / openai/gpt-oss-20b"
    mock_run = make_run("mock", None, True, metrics(1, 1), metrics(1, 1))
    assert run_label(mock_run) == "mock (MOCK)"


def test_comparison_rows_cover_the_headline_numbers():
    rows = dict((row[0], row[1:]) for row in comparison_rows(RUN_A, RUN_B))
    assert rows["Baseline success"] == ("94.0% (47/50)", "90.0% (45/50)")
    assert rows["Harness success"] == ("100.0% (50/50)", "98.0% (49/50)")
    assert rows["Recovered tasks (harness)"] == (
        "4 of 4 initially failing",
        "4 of 5 initially failing",
    )
    assert rows["Average retries (harness)"] == ("0.14 per task", "0.22 per task")


def test_format_comparison_renders_a_markdown_table():
    table = format_comparison(RUN_A, RUN_B)
    lines = table.splitlines()
    assert lines[0] == "| Metric | groq / openai/gpt-oss-20b | groq / openai/gpt-oss-120b |"
    assert lines[1] == "|---|---|---|"
    assert any(line.startswith("| Baseline success |") for line in lines)

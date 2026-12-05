"""Side by side comparison of two benchmark run files.

Usage:
    python -m harness.compare results/run_a.json results/run_b.json

Each input is a results JSON written by ``harness.run_benchmark``. The
output is a Markdown table placing the two runs next to each other on the
headline numbers: baseline success, harness success, autonomous recovery
count, and average retries. Runs made with the mock provider are labelled
MOCK so demo numbers are never mistaken for live ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_run(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run_label(run: dict) -> str:
    provider = run.get("provider", "unknown")
    model = run.get("model")
    label = f"{provider} / {model}" if model else provider
    if run.get("mock"):
        label += " (MOCK)"
    return label


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _mode_metrics(run: dict, mode: str) -> dict:
    return run.get("modes", {}).get(mode, {}).get("metrics", {})


def comparison_rows(run_a: dict, run_b: dict) -> list[tuple[str, str, str]]:
    """(metric, run A value, run B value) rows for the comparison table."""
    rows = []
    for mode, title in (("baseline", "Baseline success"), ("harness", "Harness success")):
        values = []
        for run in (run_a, run_b):
            metrics = _mode_metrics(run, mode)
            if metrics:
                values.append(
                    f"{_pct(metrics['success_rate'])} "
                    f"({metrics['success_count']}/{metrics['total_tasks']})"
                )
            else:
                values.append("n/a")
        rows.append((title, values[0], values[1]))
    harness_a = _mode_metrics(run_a, "harness")
    harness_b = _mode_metrics(run_b, "harness")
    rows.append(
        (
            "Recovered tasks (harness)",
            f"{harness_a.get('recovered_count', 0)} of "
            f"{harness_a.get('initial_failures', 0)} initially failing"
            if harness_a
            else "n/a",
            f"{harness_b.get('recovered_count', 0)} of "
            f"{harness_b.get('initial_failures', 0)} initially failing"
            if harness_b
            else "n/a",
        )
    )
    rows.append(
        (
            "Average retries (harness)",
            f"{harness_a['avg_retries']:.2f} per task" if harness_a else "n/a",
            f"{harness_b['avg_retries']:.2f} per task" if harness_b else "n/a",
        )
    )
    rows.append(
        (
            "Tasks",
            str(run_a.get("task_count", "n/a")),
            str(run_b.get("task_count", "n/a")),
        )
    )
    rows.append(
        (
            "Similarity backend",
            str(run_a.get("similarity_backend", "n/a")),
            str(run_b.get("similarity_backend", "n/a")),
        )
    )
    return rows


def format_comparison(run_a: dict, run_b: dict) -> str:
    """Render the two runs as a Markdown table."""
    lines = [
        f"| Metric | {run_label(run_a)} | {run_label(run_b)} |",
        "|---|---|---|",
    ]
    for metric, value_a, value_b in comparison_rows(run_a, run_b):
        lines.append(f"| {metric} | {value_a} | {value_b} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness.compare")
    parser.add_argument("run_a", type=Path, help="First results JSON.")
    parser.add_argument("run_b", type=Path, help="Second results JSON.")
    args = parser.parse_args(argv)
    print(format_comparison(load_run(args.run_a), load_run(args.run_b)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

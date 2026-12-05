"""Streamlit dashboard for the LLM reliability harness.

Reads the latest benchmark results (results/latest.json, written by
``python -m harness.run_benchmark``) and shows the summary metrics, a per
category breakdown, and a per task table with scores and recovery status.

Run from the project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from harness.metrics import category_breakdown  # noqa: E402
from harness.runner import TaskResult  # noqa: E402

RESULTS_FILE = PROJECT_ROOT / "results" / "latest.json"


def load_results() -> dict | None:
    if not RESULTS_FILE.exists():
        return None
    with open(RESULTS_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    st.set_page_config(page_title="LLM Reliability Harness", layout="wide")
    st.title("LLM Reliability Harness")
    st.caption(
        "Self correcting evaluation loop: deterministic validation, semantic "
        "similarity, LLM critic, retry orchestration, selective caching."
    )

    payload = load_results()
    if payload is None:
        st.warning(
            "No results found. Run a benchmark first:\n\n"
            "`python -m harness.run_benchmark --mode both --provider mock`"
        )
        return

    if payload.get("mock"):
        st.warning(
            "These results come from the MOCK provider (offline demo). "
            "They are not live benchmark numbers."
        )
    st.write(
        f"Provider: **{payload.get('provider')}** · "
        f"Similarity backend: **{payload.get('similarity_backend')}** · "
        f"Tasks: **{payload.get('task_count')}** · "
        f"Generated: {payload.get('generated_at')}"
    )

    modes = payload.get("modes", {})
    mode = st.selectbox("Mode", list(modes.keys()))
    mode_data = modes[mode]
    metrics = mode_data["metrics"]

    cols = st.columns(4)
    cols[0].metric("Success rate", f"{metrics['success_rate'] * 100:.1f}%")
    cols[1].metric("Average reliability", f"{metrics['avg_reliability']:.3f}")
    cols[2].metric("Error recovery rate", f"{metrics['recovery_rate'] * 100:.1f}%")
    cols[3].metric("Average retries", f"{metrics['avg_retries']:.2f}")
    cols = st.columns(4)
    cols[0].metric("Average latency", f"{metrics['avg_latency_ms']:.1f} ms")
    cols[1].metric("Cache hit rate", f"{metrics['cache_hit_rate'] * 100:.1f}%")
    cached = metrics.get("avg_cached_latency_ms")
    live = metrics.get("avg_live_latency_ms")
    cols[2].metric("Cached latency", "n/a" if cached is None else f"{cached:.2f} ms")
    cols[3].metric("Live latency", "n/a" if live is None else f"{live:.1f} ms")

    task_dicts = mode_data["tasks"]
    results = [
        TaskResult(
            task_id=t["task_id"],
            category=t["category"],
            mode=t["mode"],
            passed=t["passed"],
            first_attempt_passed=t["first_attempt_passed"],
            recovered=t["recovered"],
            attempts=t["attempts"],
            retries_used=t["retries_used"],
            final_score=t["final_score"],
            latency_ms=t["latency_ms"],
            cache_hit=t["cache_hit"],
            attempts_detail=[],
        )
        for t in task_dicts
    ]

    st.subheader("Per category breakdown")
    breakdown = category_breakdown(results)
    st.dataframe(
        [
            {
                "category": category,
                "tasks": values["total"],
                "success_rate": round(values["success_rate"], 3),
                "avg_reliability": round(values["avg_reliability"], 3),
                "recovered": values["recovered"],
            }
            for category, values in breakdown.items()
        ],
        use_container_width=True,
    )

    st.subheader("Per task results")
    st.dataframe(
        [
            {
                "task": t["task_id"],
                "category": t["category"],
                "passed": t["passed"],
                "reliability": round(t["final_score"], 3),
                "attempts": t["attempts"],
                "retries": t["retries_used"],
                "recovered": t["recovered"],
                "cache_hit": t["cache_hit"],
                "latency_ms": round(t["latency_ms"], 1),
            }
            for t in task_dicts
        ],
        use_container_width=True,
    )


if __name__ == "__main__":
    main()

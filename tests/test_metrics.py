from harness.metrics import category_breakdown, compute_metrics
from harness.runner import TaskResult


def make_result(**overrides):
    base = dict(
        task_id="t",
        category="factual_qa",
        mode="harness",
        passed=True,
        first_attempt_passed=True,
        recovered=False,
        attempts=1,
        retries_used=0,
        final_score=0.9,
        latency_ms=100.0,
        cache_hit=False,
        attempts_detail=[],
    )
    base.update(overrides)
    return TaskResult(**base)


def test_success_rate_and_reliability():
    results = [
        make_result(passed=True, final_score=1.0),
        make_result(passed=False, first_attempt_passed=False, final_score=0.4),
    ]
    metrics = compute_metrics(results)
    assert metrics["total_tasks"] == 2
    assert metrics["success_rate"] == 0.5
    assert metrics["avg_reliability"] == 0.7


def test_recovery_rate():
    results = [
        make_result(passed=True, first_attempt_passed=False, recovered=True),
        make_result(passed=False, first_attempt_passed=False, recovered=False),
        make_result(passed=True, first_attempt_passed=True),
    ]
    metrics = compute_metrics(results)
    assert metrics["initial_failures"] == 2
    assert metrics["recovered_count"] == 1
    assert metrics["recovery_rate"] == 0.5


def test_avg_retries_and_latency():
    results = [
        make_result(retries_used=0, latency_ms=100.0),
        make_result(retries_used=2, latency_ms=300.0),
    ]
    metrics = compute_metrics(results)
    assert metrics["avg_retries"] == 1.0
    assert metrics["avg_latency_ms"] == 200.0


def test_cache_metrics():
    results = [
        make_result(cache_hit=True, latency_ms=0.5, attempts=0),
        make_result(cache_hit=False, latency_ms=200.0),
    ]
    metrics = compute_metrics(results)
    assert metrics["cache_hits"] == 1
    assert metrics["cache_hit_rate"] == 0.5
    assert metrics["avg_cached_latency_ms"] == 0.5
    assert metrics["avg_live_latency_ms"] == 200.0


def test_empty_results():
    metrics = compute_metrics([])
    assert metrics["total_tasks"] == 0
    assert metrics["success_rate"] == 0.0
    assert metrics["avg_cached_latency_ms"] is None


def test_category_breakdown():
    results = [
        make_result(category="arithmetic", passed=True, final_score=0.9),
        make_result(category="arithmetic", passed=False, final_score=0.3),
        make_result(category="factual_qa", passed=True, final_score=1.0),
    ]
    breakdown = category_breakdown(results)
    assert breakdown["arithmetic"]["total"] == 2
    assert breakdown["arithmetic"]["success_rate"] == 0.5
    assert breakdown["factual_qa"]["success_rate"] == 1.0

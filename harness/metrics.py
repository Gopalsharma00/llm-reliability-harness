"""Aggregate metrics over a list of TaskResult objects."""

from __future__ import annotations

from .runner import TaskResult


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_metrics(results: list[TaskResult]) -> dict:
    """Summary metrics for one benchmark mode.

    * success_rate: share of tasks that ended passing.
    * avg_reliability: mean final reliability score.
    * recovery_rate: of the tasks that failed their first attempt, the
      share that ended passing (autonomous error recovery).
    * avg_retries: mean retries used per task.
    * cache_hit_rate: share of tasks served from the cache.
    * avg_cached_latency_ms / avg_live_latency_ms: mean latency for cache
      hits vs live model calls (None when a group is empty).
    """
    total = len(results)
    passed = [r for r in results if r.passed]
    initially_failed = [r for r in results if not r.first_attempt_passed and not r.cache_hit]
    recovered = [r for r in initially_failed if r.passed]
    cache_hits = [r for r in results if r.cache_hit]
    live = [r for r in results if not r.cache_hit]
    return {
        "total_tasks": total,
        "success_count": len(passed),
        "success_rate": (len(passed) / total) if total else 0.0,
        "avg_reliability": _mean([r.final_score for r in results]),
        "initial_failures": len(initially_failed),
        "recovered_count": len(recovered),
        "recovery_rate": (len(recovered) / len(initially_failed))
        if initially_failed
        else 0.0,
        "avg_retries": _mean([float(r.retries_used) for r in results]),
        "avg_latency_ms": _mean([r.latency_ms for r in results]),
        "cache_hits": len(cache_hits),
        "cache_hit_rate": (len(cache_hits) / total) if total else 0.0,
        "avg_cached_latency_ms": _mean([r.latency_ms for r in cache_hits])
        if cache_hits
        else None,
        "avg_live_latency_ms": _mean([r.latency_ms for r in live]) if live else None,
    }


def category_breakdown(results: list[TaskResult]) -> dict[str, dict]:
    """Per category success rate, mean reliability, and task count."""
    by_category: dict[str, list[TaskResult]] = {}
    for result in results:
        by_category.setdefault(result.category, []).append(result)
    breakdown: dict[str, dict] = {}
    for category, items in sorted(by_category.items()):
        breakdown[category] = {
            "total": len(items),
            "success_rate": sum(1 for r in items if r.passed) / len(items),
            "avg_reliability": _mean([r.final_score for r in items]),
            "recovered": sum(1 for r in items if r.recovered),
        }
    return breakdown


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} ms"


def format_summary(metrics: dict, mode: str, provider_name: str, is_mock: bool) -> str:
    label = "MOCK (offline demo, not a live benchmark)" if is_mock else "LIVE"
    lines = [
        f"--- {mode} mode | provider: {provider_name} | {label} ---",
        f"Tasks:                {metrics['total_tasks']}",
        f"Success rate:         {_pct(metrics['success_rate'])} "
        f"({metrics['success_count']}/{metrics['total_tasks']})",
        f"Average reliability:  {metrics['avg_reliability']:.3f}",
        f"Error recovery rate:  {_pct(metrics['recovery_rate'])} "
        f"({metrics['recovered_count']}/{metrics['initial_failures']} initially failing)",
        f"Average retries:      {metrics['avg_retries']:.2f} per query",
        f"Average latency:      {_ms(metrics['avg_latency_ms'])} per task",
        f"Cache hit rate:       {_pct(metrics['cache_hit_rate'])} "
        f"({metrics['cache_hits']} hits)",
        f"Cached latency:       {_ms(metrics['avg_cached_latency_ms'])} average",
        f"Live latency:         {_ms(metrics['avg_live_latency_ms'])} average",
    ]
    return "\n".join(lines)

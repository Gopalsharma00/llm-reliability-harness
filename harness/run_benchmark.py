"""Command line benchmark runner.

Usage:
    python -m harness.run_benchmark --mode baseline|harness|both \
        --provider mock|groq|openrouter [--model MODEL] \
        [--tasks PATH] [--fresh-cache] [--no-cache]

Writes a timestamped results JSON plus results/latest.json under the
output directory, and prints a summary per mode. Mock runs are labelled
as mock in both the JSON and the printed summary. The results JSON
records the provider, the model, and the similarity backend that
actually ran, so two runs can be placed side by side with
``python -m harness.compare``.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .cache import ResponseCache
from .critic import Critic
from .metrics import category_breakdown, compute_metrics, format_summary
from .providers import make_provider
from .runner import DEFAULT_MAX_RETRIES, HarnessRunner
from .similarity import SimilarityScorer

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_tasks(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        return data["tasks"]
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harness.run_benchmark")
    parser.add_argument("--mode", choices=["baseline", "harness", "both"], default="both")
    parser.add_argument(
        "--provider", choices=["mock", "groq", "openrouter"], default="mock"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model to run on the chosen provider (default: the provider's "
        "own default, e.g. openai/gpt-oss-120b on Groq for comparisons).",
    )
    parser.add_argument(
        "--tasks", type=Path, default=PROJECT_ROOT / "benchmark" / "tasks.json"
    )
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument(
        "--fresh-cache",
        action="store_true",
        help="Delete any existing cache database before the run.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Disable the response cache."
    )
    args = parser.parse_args(argv)

    tasks = load_tasks(args.tasks)
    args.out.mkdir(parents=True, exist_ok=True)
    cache_path = args.out / "cache.sqlite3"
    if args.fresh_cache and cache_path.exists():
        cache_path.unlink()

    modes = ["baseline", "harness"] if args.mode == "both" else [args.mode]
    scorer = SimilarityScorer()
    print(f"Similarity backend: {scorer.backend_name}")
    payload: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provider": args.provider,
        "model": None,
        "mock": args.provider == "mock",
        "similarity_backend": scorer.backend_name,
        "task_count": len(tasks),
        "modes": {},
    }

    for mode in modes:
        # A fresh provider per mode keeps MockProvider call counts (and any
        # provider side state) from leaking between baseline and harness.
        provider = make_provider(args.provider, tasks, model=args.model)
        payload["model"] = getattr(provider, "model", None)
        critic = Critic(provider)
        cache = None
        if mode == "harness" and not args.no_cache:
            cache = ResponseCache(cache_path)
        runner = HarnessRunner(
            provider, scorer, critic, cache=cache, max_retries=args.max_retries
        )
        results = runner.run(tasks, mode)
        metrics = compute_metrics(results)
        payload["modes"][mode] = {
            "metrics": metrics,
            "categories": category_breakdown(results),
            "tasks": [result.to_dict() for result in results],
        }
        print(format_summary(metrics, mode, provider.name, provider.is_mock))
        print()
        if cache is not None:
            cache.close()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_file = args.out / f"results_{args.provider}_{timestamp}.json"
    with open(run_file, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    with open(args.out / "latest.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Results written to {run_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

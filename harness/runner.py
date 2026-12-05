"""Retry orchestration: the self correcting evaluation loop.

Reliability score (harness mode) combines the three signals with fixed,
documented weights:

    reliability = 0.45 * validation_score
                + 0.30 * semantic_similarity
                + 0.25 * critic_score

* validation_score is the fraction of deterministic checks passed;
* semantic_similarity compares the response with the reference answer;
* critic_score is the LLM critic's 0 to 1 judgement.

A task PASSES when every deterministic check passes AND the reliability
score is at or above ``RELIABILITY_THRESHOLD`` (0.70). On failure the loop
retries with the validation errors and the critic's critique appended to
the prompt, up to ``max_retries`` retries (default 3). Responses that pass
with reliability at or above the cache threshold (0.80) are written to the
selective cache; later runs of the same task are served from the cache.

Baseline mode makes a single raw model call per task and scores it with
validation only, so baseline reliability is the validation fraction. It
exists to quantify what the harness loop adds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from requests.exceptions import RequestException

from .cache import ResponseCache
from .critic import Critic
from .providers import LLMProvider
from .similarity import SimilarityScorer
from .validators import validate

VALIDATION_WEIGHT = 0.45
SIMILARITY_WEIGHT = 0.30
CRITIC_WEIGHT = 0.25
RELIABILITY_THRESHOLD = 0.70
DEFAULT_MAX_RETRIES = 3


def reliability_score(validation_score: float, similarity: float, critic_score: float) -> float:
    return (
        VALIDATION_WEIGHT * validation_score
        + SIMILARITY_WEIGHT * similarity
        + CRITIC_WEIGHT * critic_score
    )


@dataclass
class AttemptRecord:
    attempt: int
    validation_score: float
    similarity: float | None
    critic_score: float | None
    reliability: float
    passed: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class TaskResult:
    task_id: str
    category: str
    mode: str
    passed: bool
    first_attempt_passed: bool
    recovered: bool
    attempts: int
    retries_used: int
    final_score: float
    latency_ms: float
    cache_hit: bool
    attempts_detail: list[AttemptRecord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class HarnessRunner:
    def __init__(
        self,
        provider: LLMProvider,
        scorer: SimilarityScorer,
        critic: Critic,
        cache: ResponseCache | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        self.provider = provider
        self.scorer = scorer
        self.critic = critic
        self.cache = cache
        self.max_retries = max_retries

    # -- baseline -----------------------------------------------------------
    def run_baseline_task(self, task: dict) -> TaskResult:
        try:
            result = self.provider.complete(task["prompt"])
        except RequestException as exc:
            return TaskResult(
                task_id=task["id"],
                category=task["category"],
                mode="baseline",
                passed=False,
                first_attempt_passed=False,
                recovered=False,
                attempts=1,
                retries_used=0,
                final_score=0.0,
                latency_ms=0.0,
                cache_hit=False,
                attempts_detail=[
                    AttemptRecord(
                        attempt=1,
                        validation_score=0.0,
                        similarity=None,
                        critic_score=None,
                        reliability=0.0,
                        passed=False,
                        errors=[f"provider error: {type(exc).__name__}: {exc}"],
                    )
                ],
            )
        validation = validate(result.text, task["validator"])
        return TaskResult(
            task_id=task["id"],
            category=task["category"],
            mode="baseline",
            passed=validation.passed,
            first_attempt_passed=validation.passed,
            recovered=False,
            attempts=1,
            retries_used=0,
            final_score=validation.score,
            latency_ms=result.latency_ms,
            cache_hit=False,
            attempts_detail=[
                AttemptRecord(
                    attempt=1,
                    validation_score=validation.score,
                    similarity=None,
                    critic_score=None,
                    reliability=validation.score,
                    passed=validation.passed,
                    errors=validation.errors,
                )
            ],
        )

    # -- harness ------------------------------------------------------------
    def run_harness_task(self, task: dict) -> TaskResult:
        prompt = task["prompt"]
        config = task["validator"]

        if self.cache is not None:
            hit = self.cache.get(prompt, config)
            if hit is not None:
                cached_response, cached_score, hit_latency = hit
                return TaskResult(
                    task_id=task["id"],
                    category=task["category"],
                    mode="harness",
                    passed=True,
                    first_attempt_passed=True,
                    recovered=False,
                    attempts=0,
                    retries_used=0,
                    final_score=cached_score,
                    latency_ms=hit_latency,
                    cache_hit=True,
                    attempts_detail=[],
                )

        total_latency = 0.0
        detail: list[AttemptRecord] = []
        feedback = ""
        first_attempt_passed = False
        passed = False
        final_score = 0.0
        attempts_made = 0
        last_text = ""

        for attempt in range(1, self.max_retries + 2):
            attempts_made = attempt
            try:
                result = self.provider.complete(prompt + feedback)
            except RequestException as exc:
                # A provider side failure (for example an intermittent
                # HTTP 400 from the model backend) counts as a failed
                # attempt; the retry loop, not a crash, is the response.
                error = f"provider error: {type(exc).__name__}: {exc}"
                if attempt == 1:
                    first_attempt_passed = False
                final_score = 0.0
                detail.append(
                    AttemptRecord(
                        attempt=attempt,
                        validation_score=0.0,
                        similarity=0.0,
                        critic_score=None,
                        reliability=0.0,
                        passed=False,
                        errors=[error],
                    )
                )
                feedback = (
                    "\n\nThe previous attempt failed with a provider error. "
                    "Please answer the original question. Output only the answer."
                )
                continue
            total_latency += result.latency_ms
            last_text = result.text
            validation = validate(result.text, config)
            similarity = self.scorer.score(task["reference"], result.text)
            try:
                critic_score, critique, critic_latency = self.critic.evaluate(
                    prompt, result.text, task["reference"]
                )
            except RequestException as exc:
                critic_score, critique, critic_latency = (
                    0.0,
                    f"critic call failed ({type(exc).__name__})",
                    0.0,
                )
            total_latency += critic_latency
            score = reliability_score(validation.score, similarity, critic_score)
            passed = validation.passed and score >= RELIABILITY_THRESHOLD
            if attempt == 1:
                first_attempt_passed = passed
            final_score = score
            detail.append(
                AttemptRecord(
                    attempt=attempt,
                    validation_score=validation.score,
                    similarity=similarity,
                    critic_score=critic_score,
                    reliability=score,
                    passed=passed,
                    errors=validation.errors,
                )
            )
            if passed:
                break
            problems = "\n".join(f"- {error}" for error in validation.errors)
            if not problems:
                problems = "- the answer scored below the reliability threshold"
            feedback = (
                "\n\nYour previous answer was:\n"
                f"{result.text}\n\n"
                "It did not pass validation. Problems found:\n"
                f"{problems}\n"
                f"Critic feedback: {critique}\n\n"
                "Please answer the original question again, fixing every "
                "problem. Output only the corrected answer."
            )

        recovered = (not first_attempt_passed) and passed
        if passed and self.cache is not None:
            self.cache.put(prompt, config, last_text, final_score)

        return TaskResult(
            task_id=task["id"],
            category=task["category"],
            mode="harness",
            passed=passed,
            first_attempt_passed=first_attempt_passed,
            recovered=recovered,
            attempts=attempts_made,
            retries_used=attempts_made - 1,
            final_score=final_score,
            latency_ms=total_latency,
            cache_hit=False,
            attempts_detail=detail,
        )

    # -- driver ---------------------------------------------------------------
    def run(self, tasks: list[dict], mode: str) -> list[TaskResult]:
        if mode == "baseline":
            return [self.run_baseline_task(task) for task in tasks]
        if mode == "harness":
            return [self.run_harness_task(task) for task in tasks]
        raise ValueError(f"Unknown mode: {mode}")

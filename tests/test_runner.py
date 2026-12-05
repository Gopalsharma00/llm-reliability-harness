import pytest

from harness.critic import Critic
from harness.providers import MockProvider
from harness.runner import HarnessRunner
from harness.similarity import SimilarityScorer

TASK_FAIL_THEN_PASS = {
    "id": "t1",
    "category": "factual_qa",
    "prompt": "What is the capital of France?",
    "reference": "Paris",
    "validator": {"checks": [{"type": "contains", "values": ["Paris"]}]},
}

TASK_PASS_FIRST_TRY = {
    "id": "t2",
    "category": "factual_qa",
    "prompt": "Which planet is known as the Red Planet?",
    "reference": "Mars",
    "validator": {"checks": [{"type": "contains", "values": ["Mars"]}]},
}


@pytest.fixture()
def scorer():
    return SimilarityScorer(backend="tfidf")


def make_runner(script, cache=None):
    provider = MockProvider(script=script)
    return HarnessRunner(provider, SimilarityScorer(backend="tfidf"), Critic(provider), cache=cache)


def test_retry_recovers_after_initial_failure():
    runner = make_runner({TASK_FAIL_THEN_PASS["prompt"]: ["I think it is London.", "Paris"]})
    result = runner.run_harness_task(TASK_FAIL_THEN_PASS)
    assert result.passed
    assert result.recovered
    assert not result.first_attempt_passed
    assert result.attempts == 2
    assert result.retries_used == 1
    assert result.final_score >= 0.80


def test_first_attempt_pass_is_not_recovered():
    runner = make_runner({TASK_PASS_FIRST_TRY["prompt"]: ["Mars"]})
    result = runner.run_harness_task(TASK_PASS_FIRST_TRY)
    assert result.passed
    assert result.first_attempt_passed
    assert not result.recovered
    assert result.attempts == 1
    assert result.retries_used == 0


def test_unrecoverable_task_exhausts_retries():
    runner = make_runner({TASK_FAIL_THEN_PASS["prompt"]: ["London"]})
    result = runner.run_harness_task(TASK_FAIL_THEN_PASS)
    assert not result.passed
    assert not result.recovered
    assert result.attempts == 4  # 1 initial + 3 retries
    assert result.retries_used == 3


def test_baseline_is_a_single_call():
    runner = make_runner({TASK_FAIL_THEN_PASS["prompt"]: ["London", "Paris"]})
    result = runner.run_baseline_task(TASK_FAIL_THEN_PASS)
    assert not result.passed
    assert result.attempts == 1
    assert result.retries_used == 0


def test_provider_error_counts_as_failed_attempt_then_recovers():
    import requests

    from harness.providers import LLMProvider, ProviderResponse

    class FlakyProvider(LLMProvider):
        name = "flaky"

        def __init__(self):
            self.calls = 0
            self.mock = MockProvider(
                script={TASK_FAIL_THEN_PASS["prompt"]: ["Paris"]}
            )

        def complete(self, prompt, system=None):
            self.calls += 1
            if system and "critic" in system.lower():
                return self.mock.complete(prompt, system=system)
            if self.calls == 1:
                raise requests.exceptions.HTTPError("400 Bad Request")
            return ProviderResponse(text="Paris", latency_ms=1.0)

    provider = FlakyProvider()
    runner = HarnessRunner(
        provider, SimilarityScorer(backend="tfidf"), Critic(provider)
    )
    result = runner.run_harness_task(TASK_FAIL_THEN_PASS)
    assert result.passed
    assert result.recovered
    assert result.attempts == 2
    assert "provider error" in result.attempts_detail[0].errors[0]


def test_cache_hit_on_second_run(tmp_path):
    from harness.cache import ResponseCache

    cache = ResponseCache(tmp_path / "cache.sqlite3")
    runner = make_runner({TASK_PASS_FIRST_TRY["prompt"]: ["Mars"]}, cache=cache)
    first = runner.run_harness_task(TASK_PASS_FIRST_TRY)
    assert not first.cache_hit
    assert first.passed
    second = runner.run_harness_task(TASK_PASS_FIRST_TRY)
    assert second.cache_hit
    assert second.passed
    assert second.attempts == 0
    cache.close()

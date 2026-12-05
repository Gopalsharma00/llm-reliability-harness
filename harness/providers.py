"""LLM provider interface and implementations.

Providers expose a single method, ``complete(prompt, system=None)``, which
returns a :class:`ProviderResponse` with the generated text and the measured
latency. Three providers ship with the project:

* :class:`GroqProvider` - Groq's OpenAI compatible API (llama-3.1-8b-instant).
* :class:`OpenRouterProvider` - OpenRouter's OpenAI compatible API.
* :class:`MockProvider` - a deterministic offline provider used by the tests
  and the demo. It returns canned answers; a scripted subset of tasks first
  receives a deliberately wrong or malformed answer so the retry loop has
  something visible to fix.
"""

from __future__ import annotations

import json
import os
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import requests


@dataclass
class ProviderResponse:
    text: str
    latency_ms: float


class LLMProvider(ABC):
    """Base class for all providers."""

    name: str = "base"
    is_mock: bool = False

    @abstractmethod
    def complete(self, prompt: str, system: str | None = None) -> ProviderResponse:
        """Return the model's completion for ``prompt``."""
        raise NotImplementedError


class OpenAICompatibleProvider(LLMProvider):
    """Shared implementation for OpenAI compatible chat completion APIs."""

    def __init__(self, base_url: str, model: str, api_key: str, name: str):
        if not api_key:
            raise ValueError(
                f"No API key configured for provider '{name}'. "
                "Set the matching environment variable first."
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = name

    def complete(self, prompt: str, system: str | None = None) -> ProviderResponse:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        start = time.perf_counter()
        resp = self._post_with_backoff(messages)
        latency_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        return ProviderResponse(text=text, latency_ms=latency_ms)

    def _post_with_backoff(self, messages: list[dict], max_retries: int = 6):
        """POST with exponential backoff on HTTP 429 and 5xx responses."""
        delay = 5.0
        last_response = None
        for attempt in range(max_retries + 1):
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": messages,
                    "temperature": 0.2,
                },
                timeout=120,
            )
            last_response = resp
            if resp.status_code not in (429, 500, 502, 503, 504):
                resp.raise_for_status()
                return resp
            if attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else delay
                time.sleep(min(wait, 60.0))
                delay *= 2
        assert last_response is not None
        last_response.raise_for_status()
        return last_response


class GroqProvider(OpenAICompatibleProvider):
    """Groq provider. Key from env GROQ_API_KEY, model llama-3.1-8b-instant."""

    def __init__(self, model: str | None = None, api_key: str | None = None):
        super().__init__(
            base_url="https://api.groq.com/openai/v1",
            model=model or os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
            api_key=api_key if api_key is not None else os.environ.get("GROQ_API_KEY", ""),
            name="groq",
        )


class OpenRouterProvider(OpenAICompatibleProvider):
    """OpenRouter provider. Key from env OPENROUTER_API_KEY.

    The model is configurable through the ``model`` argument or the
    OPENROUTER_MODEL environment variable.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None):
        super().__init__(
            base_url="https://openrouter.ai/api/v1",
            model=model
            or os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct"),
            api_key=api_key
            if api_key is not None
            else os.environ.get("OPENROUTER_API_KEY", ""),
            name="openrouter",
        )


# ---------------------------------------------------------------------------
# Mock provider (offline, deterministic)
# ---------------------------------------------------------------------------

_GENERIC_WRONG = "I am not sure, but I think the answer might be something else entirely."


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _corrupt(task: dict, variant: int) -> str:
    """Return a deliberately wrong or malformed version of a task's reference.

    The corruption strategy depends on the task's validator checks so the
    failure is realistic for that task type. ``variant`` 2 always falls back
    to a generic wrong answer.
    """
    reference = task["reference"]
    checks = task.get("validator", {}).get("checks", [])
    types = {c.get("type") for c in checks}

    if variant >= 2:
        return _GENERIC_WRONG
    if "json_keys" in types:
        return (
            "Here is the JSON you requested: "
            + reference
            + " Let me know if you need anything else!"
        )
    if "numeric" in types:
        match = re.search(r"-?\d+(?:\.\d+)?", reference)
        if match:
            value = float(match.group(0))
            bumped = value + 7
            bumped_str = str(int(bumped)) if bumped == int(bumped) else str(bumped)
            return reference[: match.start()] + bumped_str + reference[match.end():]
        for check in checks:
            if check.get("type") == "numeric" and "expected" in check:
                return str(check["expected"] + 7)
        return _GENERIC_WRONG
    if "python_syntax" in types:
        return "```python\n" + reference + "\n```"
    return _GENERIC_WRONG


def build_mock_script(tasks: list[dict]) -> dict[str, list[str]]:
    """Build the MockProvider script for a benchmark task list.

    Deterministic assignment, based on each task's position in the list:

    * every third task (index % 3 == 0) fails its first attempt, then succeeds;
    * every tenth task starting at index 4 (index % 10 == 4) fails its first
      two attempts, then succeeds;
    * every other task answers correctly on the first attempt.

    Keys are the task prompts; the mock matches by substring, so retry
    prompts (original prompt plus feedback) still hit the same script entry.
    """
    script: dict[str, list[str]] = {}
    for index, task in enumerate(tasks):
        reference = task["reference"]
        if index % 10 == 4:
            script[task["prompt"]] = [
                _corrupt(task, 1),
                _corrupt(task, 2),
                reference,
            ]
        elif index % 3 == 0:
            script[task["prompt"]] = [_corrupt(task, 1), reference]
        else:
            script[task["prompt"]] = [reference]
    return script


class MockProvider(LLMProvider):
    """Deterministic offline provider for tests and demos.

    ``script`` maps a substring of the incoming prompt to a list of canned
    responses, returned in order across successive calls (the last response
    repeats). When called as a critic (``system="critic"``) it scores the
    candidate against the reference embedded in the critic prompt with a
    fixed, deterministic rule.
    """

    name = "mock"
    is_mock = True

    def __init__(self, script: dict[str, list[str]] | None = None):
        self.script = script or {}
        self._counts: dict[str, int] = {}

    def _match(self, prompt: str) -> str | None:
        for key in self.script:
            if key in prompt:
                return key
        return None

    def _critic_response(self, prompt: str) -> str:
        sections = prompt.split("<<<")
        # Critic prompt format: ... <<< reference >>> ... <<< candidate >>>
        reference = ""
        candidate = ""
        if len(sections) >= 5:
            reference = sections[1].split(">>>")[0].strip()
            candidate = sections[3].split(">>>")[0].strip()
        ref_n = _normalize(reference)
        cand_n = _normalize(candidate)
        if cand_n and cand_n == ref_n:
            score, critique = 0.95, "Response matches the reference answer."
        elif cand_n and ref_n and (ref_n in cand_n or cand_n in ref_n):
            score, critique = 0.80, "Response covers the reference content."
        else:
            ref_tokens = set(ref_n.split())
            cand_tokens = set(cand_n.split())
            overlap = (
                len(ref_tokens & cand_tokens) / len(ref_tokens) if ref_tokens else 0.0
            )
            if overlap >= 0.5:
                score, critique = 0.60, "Response is partially aligned with the reference."
            else:
                score, critique = 0.35, "Response diverges from the reference answer."
        return json.dumps({"score": score, "critique": critique})

    def complete(self, prompt: str, system: str | None = None) -> ProviderResponse:
        start = time.perf_counter()
        if system and "critic" in system.lower():
            text = self._critic_response(prompt)
        else:
            key = self._match(prompt)
            if key is not None:
                idx = self._counts.get(key, 0)
                self._counts[key] = idx + 1
                responses = self.script[key]
                text = responses[min(idx, len(responses) - 1)]
            else:
                text = _GENERIC_WRONG
        # Small fixed delay so live call latency is visibly above cache latency.
        time.sleep(0.002)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ProviderResponse(text=text, latency_ms=latency_ms)


def make_provider(
    name: str, tasks: list[dict] | None = None, model: str | None = None
) -> LLMProvider:
    """Factory used by the CLI. A fresh instance is created per run/mode so
    MockProvider call counts never leak between baseline and harness runs.

    ``model`` selects the provider's model; when it is None each provider
    falls back to its environment variable and then its built in default.
    The mock provider ignores it (it has no model).
    """
    name = name.lower()
    if name == "mock":
        return MockProvider(script=build_mock_script(tasks or []))
    if name == "groq":
        return GroqProvider(model=model)
    if name == "openrouter":
        return OpenRouterProvider(model=model)
    raise ValueError(f"Unknown provider: {name}")

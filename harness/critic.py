"""LLM critic evaluation.

The critic asks the provider to score a candidate response against a
reference answer using a fixed rubric, and parses a 0 to 1 score plus a
short critique out of the reply. With :class:`MockProvider` the scores are
deterministic (see providers.py).

The reference and candidate are embedded between ``<<<`` / ``>>>``
delimiters so the mock critic can extract them reliably, and so real
models can tell the sections apart.
"""

from __future__ import annotations

import json
import re

from .providers import LLMProvider

CRITIC_SYSTEM = (
    "You are a critic that evaluates candidate answers against a reference "
    "answer. Respond only with a JSON object."
)

_CRITIC_TEMPLATE = """You are a strict evaluator. Score the candidate response
against the reference answer for the task below.

Rubric:
- 1.0: fully correct and complete, matches the reference in substance.
- 0.8: mostly correct, only minor issues.
- 0.5: partially correct, important gaps or errors.
- 0.2: mostly wrong.
- 0.0: wrong, empty, or off topic.

Task prompt:
{task_prompt}

Reference answer:
<<<
{reference}
>>>
<<<END REFERENCE>>>

Candidate response:
<<<
{response}
>>>
<<<END CANDIDATE>>>

Respond with ONLY a JSON object of the form:
{{"score": <number between 0 and 1>, "critique": "<one or two sentences>"}}"""


class Critic:
    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def evaluate(
        self, task_prompt: str, response: str, reference: str
    ) -> tuple[float, str, float]:
        """Return (score, critique, latency_ms)."""
        prompt = _CRITIC_TEMPLATE.format(
            task_prompt=task_prompt, reference=reference, response=response
        )
        result = self.provider.complete(prompt, system=CRITIC_SYSTEM)
        score, critique = self._parse(result.text)
        return score, critique, result.latency_ms

    @staticmethod
    def _parse(text: str) -> tuple[float, str]:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                score = float(data.get("score", 0.0))
                critique = str(data.get("critique", "")).strip()
                return max(0.0, min(1.0, score)), critique
            except (ValueError, TypeError, AttributeError):
                pass
        number = re.search(r'"?score"?\s*[:=]\s*(0?\.\d+|1(?:\.0+)?|0)', text)
        if number:
            return max(0.0, min(1.0, float(number.group(1)))), "Parsed from critic text."
        return 0.5, "Critic output could not be parsed; neutral score used."

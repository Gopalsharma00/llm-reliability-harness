"""Deterministic validation checks for model responses.

Each benchmark task carries a validator config of the form::

    {"checks": [ {<check>}, {<check>}, ... ]}

A response passes validation only when every check passes. Supported check
types:

* ``numeric``      - extract numbers from the response; pass when any is
                     within ``tolerance`` of ``expected``.
* ``exact``        - normalised string equality with ``value``.
* ``contains``     - every string in ``values`` appears in the response.
* ``not_contains`` - no string in ``values`` appears in the response.
* ``regex``        - ``pattern`` matches somewhere in the response.
* ``json_keys``    - the whole response parses as a JSON object containing
                     ``keys``; optional ``types`` maps a key to a JSON type
                     name ("string", "number", "boolean", "array", "object").
* ``length``       - character and/or word count within the given bounds
                     (``min_chars``, ``max_chars``, ``min_words``, ``max_words``).
* ``python_syntax``- the response parses as Python source via ``ast.parse``.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    passed: bool
    score: float  # fraction of checks passed, 0.0 to 1.0
    checks: dict[str, bool] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _normalize(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text.strip(" .!?")


def _check_numeric(response: str, check: dict) -> tuple[bool, str | None]:
    expected = float(check["expected"])
    tolerance = float(check.get("tolerance", 0.01))
    found = [float(m) for m in _NUMBER_RE.findall(response)]
    if not found:
        return False, f"no number found in response, expected {expected}"
    if any(abs(value - expected) <= tolerance for value in found):
        return True, None
    return False, f"numeric answer {found} does not match expected {expected}"


def _check_exact(response: str, check: dict) -> tuple[bool, str | None]:
    if _normalize(response) == _normalize(str(check["value"])):
        return True, None
    return False, f"response is not exactly '{check['value']}'"


def _check_contains(response: str, check: dict) -> tuple[bool, str | None]:
    case_sensitive = check.get("case_sensitive", False)
    haystack = response if case_sensitive else response.lower()
    missing = []
    for value in check["values"]:
        needle = value if case_sensitive else value.lower()
        if needle not in haystack:
            missing.append(value)
    if missing:
        return False, f"response is missing required text: {missing}"
    return True, None


def _check_not_contains(response: str, check: dict) -> tuple[bool, str | None]:
    case_sensitive = check.get("case_sensitive", False)
    haystack = response if case_sensitive else response.lower()
    present = []
    for value in check["values"]:
        needle = value if case_sensitive else value.lower()
        if needle in haystack:
            present.append(value)
    if present:
        return False, f"response contains forbidden text: {present}"
    return True, None


def _check_regex(response: str, check: dict) -> tuple[bool, str | None]:
    if re.search(check["pattern"], response):
        return True, None
    return False, f"response does not match pattern {check['pattern']!r}"


_JSON_TYPE_CHECKS = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def _check_json_keys(response: str, check: dict) -> tuple[bool, str | None]:
    try:
        parsed = json.loads(response.strip())
    except (json.JSONDecodeError, ValueError):
        return False, "response is not valid JSON"
    if not isinstance(parsed, dict):
        return False, "response JSON is not an object"
    missing = [key for key in check["keys"] if key not in parsed]
    if missing:
        return False, f"JSON object is missing keys: {missing}"
    for key, type_name in check.get("types", {}).items():
        checker = _JSON_TYPE_CHECKS.get(type_name)
        if checker is not None and key in parsed and not checker(parsed[key]):
            return False, f"JSON key '{key}' is not of type {type_name}"
    return True, None


def _check_length(response: str, check: dict) -> tuple[bool, str | None]:
    chars = len(response)
    words = len(response.split())
    if "min_chars" in check and chars < check["min_chars"]:
        return False, f"response too short: {chars} chars, minimum {check['min_chars']}"
    if "max_chars" in check and chars > check["max_chars"]:
        return False, f"response too long: {chars} chars, maximum {check['max_chars']}"
    if "min_words" in check and words < check["min_words"]:
        return False, f"response too short: {words} words, minimum {check['min_words']}"
    if "max_words" in check and words > check["max_words"]:
        return False, f"response too long: {words} words, maximum {check['max_words']}"
    return True, None


def _check_python_syntax(response: str, check: dict) -> tuple[bool, str | None]:
    try:
        ast.parse(response)
    except SyntaxError as exc:
        return False, f"response is not valid Python syntax: {exc.msg}"
    return True, None


_CHECK_FUNCS = {
    "numeric": _check_numeric,
    "exact": _check_exact,
    "contains": _check_contains,
    "not_contains": _check_not_contains,
    "regex": _check_regex,
    "json_keys": _check_json_keys,
    "length": _check_length,
    "python_syntax": _check_python_syntax,
}


def validate(response: str, config: dict | list) -> ValidationResult:
    """Run every check in ``config`` against ``response``.

    ``config`` may be ``{"checks": [...]}`` or a bare list of checks.
    """
    checks = config.get("checks", []) if isinstance(config, dict) else list(config)
    results: dict[str, bool] = {}
    errors: list[str] = []
    for index, check in enumerate(checks):
        check_type = check.get("type")
        func = _CHECK_FUNCS.get(check_type)
        label = f"{check_type}[{index}]"
        if func is None:
            results[label] = False
            errors.append(f"unknown check type: {check_type}")
            continue
        ok, error = func(response, check)
        results[label] = ok
        if not ok and error:
            errors.append(error)
    passed = all(results.values()) if results else False
    score = (sum(results.values()) / len(results)) if results else 0.0
    return ValidationResult(passed=passed, score=score, checks=results, errors=errors)

from harness.validators import validate


def cfg(*checks):
    return {"checks": list(checks)}


def test_numeric_pass_and_fail():
    config = cfg({"type": "numeric", "expected": 42, "tolerance": 0})
    assert validate("The answer is 42.", config).passed
    assert not validate("The answer is 41.", config).passed
    assert not validate("No number here.", config).passed


def test_numeric_tolerance():
    config = cfg({"type": "numeric", "expected": 3.14, "tolerance": 0.01})
    assert validate("3.14159", config).passed
    assert not validate("3.20", config).passed


def test_exact_normalized():
    config = cfg({"type": "exact", "value": "Au"})
    assert validate("  au. ", config).passed
    assert not validate("Ag", config).passed


def test_contains_and_not_contains():
    config = cfg(
        {"type": "contains", "values": ["Paris", "France"]},
        {"type": "not_contains", "values": ["London"]},
    )
    assert validate("Paris is in France.", config).passed
    result = validate("Paris is in London.", config)
    assert not result.passed
    assert result.score == 0.0


def test_regex():
    config = cfg({"type": "regex", "pattern": "^THE QUICK BROWN FOX$"})
    assert validate("THE QUICK BROWN FOX", config).passed
    assert not validate("the quick brown fox", config).passed


def test_json_keys_valid():
    config = cfg(
        {
            "type": "json_keys",
            "keys": ["name", "age"],
            "types": {"name": "string", "age": "number"},
        }
    )
    assert validate('{"name": "Maria", "age": 29}', config).passed


def test_json_keys_missing_key_and_wrong_type():
    config = cfg(
        {
            "type": "json_keys",
            "keys": ["name", "age"],
            "types": {"age": "number"},
        }
    )
    assert not validate('{"name": "Maria"}', config).passed
    assert not validate('{"name": "Maria", "age": "29"}', config).passed


def test_json_keys_rejects_prose_wrapped_json():
    config = cfg({"type": "json_keys", "keys": ["ok"]})
    assert not validate('Here is the JSON: {"ok": true} Hope that helps!', config).passed
    assert not validate("not json at all", config).passed


def test_length_words():
    config = cfg({"type": "length", "min_words": 2, "max_words": 4})
    assert validate("one two three", config).passed
    assert not validate("one", config).passed
    assert not validate("one two three four five", config).passed


def test_python_syntax():
    config = cfg({"type": "python_syntax"})
    assert validate("def add(a, b):\n    return a + b", config).passed
    assert not validate("```python\ndef add(a, b):\n    return a + b\n```", config).passed
    assert not validate("def broken(:", config).passed


def test_score_is_fraction_of_checks():
    config = cfg(
        {"type": "contains", "values": ["yes"]},
        {"type": "contains", "values": ["no"]},
    )
    result = validate("yes indeed", config)
    assert not result.passed
    assert result.score == 0.5
    assert len(result.errors) == 1

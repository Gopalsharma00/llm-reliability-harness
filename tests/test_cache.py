import pytest

from harness.cache import CACHE_THRESHOLD, ResponseCache, cache_key

CONFIG = {"checks": [{"type": "contains", "values": ["Paris"]}]}


@pytest.fixture()
def cache(tmp_path):
    store = ResponseCache(tmp_path / "cache.sqlite3")
    yield store
    store.close()


def test_below_threshold_is_not_stored(cache):
    stored = cache.put("prompt", CONFIG, "some response", CACHE_THRESHOLD - 0.01)
    assert stored is False
    assert cache.get("prompt", CONFIG) is None
    assert cache.count() == 0


def test_at_threshold_is_stored(cache):
    stored = cache.put("prompt", CONFIG, "some response", CACHE_THRESHOLD)
    assert stored is True
    hit = cache.get("prompt", CONFIG)
    assert hit is not None
    response, score, latency_ms = hit
    assert response == "some response"
    assert score == CACHE_THRESHOLD
    assert latency_ms >= 0.0


def test_above_threshold_is_stored(cache):
    assert cache.put("prompt", CONFIG, "great response", 0.97) is True
    hit = cache.get("prompt", CONFIG)
    assert hit is not None
    assert hit[0] == "great response"
    assert hit[1] == 0.97


def test_key_depends_on_validator_config():
    other_config = {"checks": [{"type": "contains", "values": ["London"]}]}
    assert cache_key("prompt", CONFIG) != cache_key("prompt", other_config)
    assert cache_key("prompt", CONFIG) == cache_key("prompt", dict(CONFIG))


def test_different_prompts_do_not_collide(cache):
    cache.put("prompt a", CONFIG, "response a", 0.9)
    assert cache.get("prompt b", CONFIG) is None

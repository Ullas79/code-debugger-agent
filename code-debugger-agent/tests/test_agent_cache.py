"""Tests for the read-only LLM response cache.

The cache is a thin LRU keyed by ``(file_hash, prompt_version, model)``.
We test it directly (no FastAPI) so the tests are fast and don't
require a real LLM.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agent_cache import (
    CacheKey,
    CacheStats,
    LLMCache,
    get_default_cache,
    hash_file_content,
    reset_default_cache,
)


# ---------------------------------------------------------------------------
# CacheKey
# ---------------------------------------------------------------------------
class TestCacheKey:
    def test_keys_with_same_components_are_equal(self):
        a = CacheKey(file_hash="abc", prompt_version="v1", model="m")
        b = CacheKey(file_hash="abc", prompt_version="v1", model="m")
        assert a == b
        assert hash(a) == hash(b)

    def test_keys_differ_in_any_component(self):
        base = CacheKey(file_hash="abc", prompt_version="v1", model="m")
        assert base != CacheKey(file_hash="xyz", prompt_version="v1", model="m")
        assert base != CacheKey(file_hash="abc", prompt_version="v2", model="m")
        assert base != CacheKey(file_hash="abc", prompt_version="v1", model="n")

    def test_str_is_compact(self):
        k = CacheKey(file_hash="abcdef1234567890", prompt_version="v1", model="m")
        s = str(k)
        # Truncated file_hash, then prompt_version, then model.
        assert s == "abcdef123456:v1:m"


# ---------------------------------------------------------------------------
# hash_file_content
# ---------------------------------------------------------------------------
class TestHashFileContent:
    def test_same_content_produces_same_hash(self):
        assert hash_file_content("hello") == hash_file_content("hello")

    def test_different_content_produces_different_hash(self):
        assert hash_file_content("hello") != hash_file_content("world")

    def test_hash_is_hex_sha256(self):
        h = hash_file_content("x")
        # SHA-256 hex is 64 chars, lowercase, hex chars only.
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)


# ---------------------------------------------------------------------------
# LLMCache basic operations
# ---------------------------------------------------------------------------
class TestLLMCacheBasic:
    def test_get_miss_returns_none(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v1", model="m")
        assert cache.get(key) is None

    def test_put_then_get(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v1", model="m")
        cache.put(key, "response-1")
        assert cache.get(key) == "response-1"

    def test_put_overwrites_existing(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v1", model="m")
        cache.put(key, "old")
        cache.put(key, "new")
        assert cache.get(key) == "new"
        # Overwrite is not counted as an insert.
        stats = cache.stats()
        assert stats.inserts == 1

    def test_max_entries_must_be_positive(self):
        with pytest.raises(ValueError):
            LLMCache(max_entries=0)
        with pytest.raises(ValueError):
            LLMCache(max_entries=-1)

    def test_len(self):
        cache = LLMCache(max_entries=4)
        assert len(cache) == 0
        cache.put(CacheKey(file_hash="a", prompt_version="v", model="m"), "x")
        assert len(cache) == 1

    def test_contains(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v", model="m")
        assert key not in cache
        cache.put(key, "x")
        assert key in cache

    def test_clear_preserves_stats(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v", model="m")
        cache.put(key, "x")
        cache.get(key)  # hit
        cache.get(CacheKey(file_hash="b", prompt_version="v", model="m"))  # miss
        cache.clear()
        assert len(cache) == 0
        stats = cache.stats()
        assert stats.hits == 1
        assert stats.misses == 1
        assert stats.inserts == 1


# ---------------------------------------------------------------------------
# LRU eviction
# ---------------------------------------------------------------------------
class TestLLMEviction:
    def test_evicts_least_recently_used(self):
        cache = LLMCache(max_entries=2)
        k1 = CacheKey(file_hash="1", prompt_version="v", model="m")
        k2 = CacheKey(file_hash="2", prompt_version="v", model="m")
        k3 = CacheKey(file_hash="3", prompt_version="v", model="m")
        cache.put(k1, "a")
        cache.put(k2, "b")
        # Touch k1 so k2 becomes the LRU.
        assert cache.get(k1) == "a"
        # Inserting k3 should evict k2.
        cache.put(k3, "c")
        assert k1 in cache
        assert k2 not in cache
        assert k3 in cache
        assert cache.stats().evictions == 1

    def test_update_existing_does_not_evict(self):
        cache = LLMCache(max_entries=2)
        k1 = CacheKey(file_hash="1", prompt_version="v", model="m")
        k2 = CacheKey(file_hash="2", prompt_version="v", model="m")
        cache.put(k1, "a")
        cache.put(k2, "b")
        # Update k1 — should not trigger eviction of k2.
        cache.put(k1, "A")
        assert k1 in cache
        assert k2 in cache
        assert cache.stats().evictions == 0

    def test_eviction_under_churn(self):
        cache = LLMCache(max_entries=3)
        for i in range(10):
            cache.put(
                CacheKey(file_hash=f"f{i}", prompt_version="v", model="m"),
                f"r{i}",
            )
        assert len(cache) == 3
        stats = cache.stats()
        assert stats.inserts == 10
        assert stats.evictions == 7


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------
class TestCacheStats:
    def test_initial_stats_are_zero(self):
        cache = LLMCache(max_entries=4)
        stats = cache.stats()
        assert stats.hits == 0
        assert stats.misses == 0
        assert stats.evictions == 0
        assert stats.inserts == 0

    def test_hit_and_miss_counted(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v", model="m")
        cache.put(key, "x")
        cache.get(key)  # hit
        cache.get(key)  # hit
        cache.get(CacheKey(file_hash="b", prompt_version="v", model="m"))  # miss
        stats = cache.stats()
        assert stats.hits == 2
        assert stats.misses == 1

    def test_stats_returns_snapshot(self):
        cache = LLMCache(max_entries=4)
        key = CacheKey(file_hash="a", prompt_version="v", model="m")
        cache.put(key, "x")
        s1 = cache.stats()
        cache.get(key)
        s2 = cache.stats()
        # s1 was taken before the hit, so its hit count is 0.
        assert s1.hits == 0
        assert s2.hits == 1


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------
class TestCacheConcurrency:
    def test_concurrent_puts_dont_corrupt(self):
        cache = LLMCache(max_entries=1000)

        def worker(i: int) -> None:
            for j in range(50):
                cache.put(
                    CacheKey(file_hash=f"f{i}-{j}", prompt_version="v", model="m"),
                    f"r{i}-{j}",
                )

        with ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(worker, range(20)))

        assert len(cache) == 1000
        assert cache.stats().inserts == 1000

    def test_concurrent_gets_and_puts(self):
        cache = LLMCache(max_entries=100)
        for i in range(100):
            cache.put(
                CacheKey(file_hash=f"f{i}", prompt_version="v", model="m"),
                f"r{i}",
            )

        errors: list = []

        def reader() -> None:
            try:
                for _ in range(1000):
                    key = CacheKey(file_hash="f0", prompt_version="v", model="m")
                    assert cache.get(key) == "r0"
            except Exception as exc:
                errors.append(exc)

        def writer() -> None:
            try:
                for i in range(1000):
                    key = CacheKey(
                        file_hash=f"f{i % 100}",
                        prompt_version="v",
                        model="m",
                    )
                    cache.put(key, f"updated-{i}")
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=reader) for _ in range(4)
        ] + [
            threading.Thread(target=writer) for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, errors


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------
class TestDefaultCache:
    def test_get_default_cache_returns_singleton(self):
        reset_default_cache()
        a = get_default_cache()
        b = get_default_cache()
        assert a is b

    def test_reset_creates_new_instance(self):
        reset_default_cache()
        a = get_default_cache()
        reset_default_cache()
        b = get_default_cache()
        assert a is not b

    def test_default_cache_size_from_env(self, monkeypatch):
        monkeypatch.setenv("AGENT_CACHE_MAX_ENTRIES", "16")
        reset_default_cache()
        cache = get_default_cache()
        assert cache._max_entries == 16
        reset_default_cache()

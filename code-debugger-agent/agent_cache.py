"""Read-only LRU cache for LLM responses.

The debugging agent makes many read-only LLM calls — "explain this
error", "what does this function do", "summarise this file". When the
file content and the prompt template haven't changed, the answer is
deterministic (we set ``temperature=0`` by default). We cache those
responses in memory, keyed by:

    (file_content_hash, prompt_version, model_name)

Why not a TTL? The file hash is the source of truth — if the file
changes, the hash changes, and the cache key changes. No TTL needed.

Why an LRU and not unbounded? A long-running server with many files
would grow the cache without bound. LRU evicts the least-recently-used
entries when we're at capacity. Default capacity is 256 entries — each
entry holds a string of maybe a few KB, so the worst case is ~1 MB.

Thread safety: the cache is guarded by a lock. Reads and writes are
O(1) on average. The lock is held only for the dict operation, not
for hashing, so concurrent calls don't serialise on hash computation.

Why not use ``functools.lru_cache``? We need:
  - a hashable key that includes the file content (not just args)
  - a bounded size with LRU eviction
  - stats (hits, misses, evictions) for the ``/metrics`` endpoint
``functools.lru_cache`` doesn't expose stats and doesn't let us inspect
or clear entries.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CacheKey:
    """Hashable key for the LLM response cache.

    Components:
        file_hash: SHA-256 of the file content (or empty for prompt-only)
        prompt_version: bump this when the prompt template changes
        model: model name (different models may give different answers)
    """
    file_hash: str
    prompt_version: str
    model: str

    def __str__(self) -> str:
        return f"{self.file_hash[:12]}:{self.prompt_version}:{self.model}"


@dataclass
class CacheStats:
    """Counters for the /metrics endpoint."""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    inserts: int = 0


class LLMCache:
    """Thread-safe LRU cache for read-only LLM responses.

    Usage::

        cache = LLMCache(max_entries=256)
        key = CacheKey(file_hash=hash(content), prompt_version="v1", model=model_name)
        cached = cache.get(key)
        if cached is not None:
            return cached
        response = llm.invoke(prompt)
        cache.put(key, response)
        return response

    The cache is process-local. We don't share it across processes —
    the debugging server runs as a single Python process, and a shared
    cache would need Redis or a similar store, which is out of scope
    for the 8 GB hardware budget.
    """

    def __init__(self, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._max_entries = max_entries
        self._data: "OrderedDict[CacheKey, str]" = OrderedDict()
        self._lock = threading.Lock()
        self._stats = CacheStats()

    def get(self, key: CacheKey) -> Optional[str]:
        """Return the cached response for ``key``, or None.

        On a hit, the entry is moved to the end of the LRU order
        (most-recently-used).
        """
        with self._lock:
            try:
                value = self._data[key]
            except KeyError:
                self._stats.misses += 1
                return None
            # Move to end (most-recently-used).
            self._data.move_to_end(key)
            self._stats.hits += 1
            return value

    def put(self, key: CacheKey, value: str) -> None:
        """Insert or update ``key`` with ``value``.

        If the cache is at capacity, the least-recently-used entry is
        evicted to make room.
        """
        with self._lock:
            if key in self._data:
                # Update existing entry; move to end.
                self._data[key] = value
                self._data.move_to_end(key)
                return
            if len(self._data) >= self._max_entries:
                # Evict the oldest (least-recently-used) entry.
                self._data.popitem(last=False)
                self._stats.evictions += 1
            self._data[key] = value
            self._stats.inserts += 1

    def clear(self) -> None:
        """Drop all entries. Stats are preserved."""
        with self._lock:
            self._data.clear()

    def stats(self) -> CacheStats:
        """Return a snapshot of the current counters."""
        with self._lock:
            return CacheStats(
                hits=self._stats.hits,
                misses=self._stats.misses,
                evictions=self._stats.evictions,
                inserts=self._stats.inserts,
            )

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._data


def hash_file_content(content: str) -> str:
    """SHA-256 hex digest of a string.

    Used as the file_hash component of a CacheKey. SHA-256 is overkill
    for collision avoidance (we're not adversarial), but it's the same
    primitive the agent's tools use, so we reuse it.
    """
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
# One cache per process. The size is configurable via env var so
# production can bump it without code changes.
_default_cache: Optional[LLMCache] = None
_default_cache_lock = threading.Lock()


def get_default_cache() -> LLMCache:
    """Return the process-wide LLM cache.

    Size is read from ``AGENT_CACHE_MAX_ENTRIES`` on first call.
    Default: 256 entries.
    """
    import os
    global _default_cache
    with _default_cache_lock:
        if _default_cache is None:
            max_entries = int(os.getenv("AGENT_CACHE_MAX_ENTRIES", "256"))
            _default_cache = LLMCache(max_entries=max_entries)
        return _default_cache


def reset_default_cache() -> None:
    """Drop the singleton. Test-only — used to reset between test runs."""
    global _default_cache
    with _default_cache_lock:
        _default_cache = None


__all__ = [
    "CacheKey",
    "CacheStats",
    "LLMCache",
    "hash_file_content",
    "get_default_cache",
    "reset_default_cache",
]

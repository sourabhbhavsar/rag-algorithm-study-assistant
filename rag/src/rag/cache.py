"""A persistent cache for the two slow, deterministic things this system does: calling a model and embedding text.

    python -m rag.cache stats            # what is stored
    python -m rag.cache clear            # forget everything (or: clear chat / clear embed)

Storage is the standard `diskcache` library (SQLite-backed, safe across processes, with a size limit, least-recently-used
eviction, optional expiry and hit/miss counters). What is ours is only the part no library can know: WHAT to cache and
what the key is.

THE ONE IDEA: cache at the boundary where the inputs fully determine the output, and make the key a hash of ALL the
inputs. A chat call's key covers the model, temperature, token cap, the complete messages (so the exact passages and
instructions) and the output schema. If any of them changes, the key changes, so a stale entry can never be returned:
there is no invalidation logic to get wrong. The same wrapper therefore caches whole answers, the grader and the
rewriter alike, because they are all just chat calls.

What is cached:
  chat    replies of a model called with temperature 0 (a random reply would be wrong to replay)
  embed   one vector per (embedding model, text)

What is NOT handled, on purpose:
  * the same model name pointing at new weights after `ollama pull`: run `python -m rag.cache clear`
  * "semantic" caching of near-duplicate questions (GPTCache does this): a wrong hit would return another question's answer

The cache holds prompts, so it contains book text and stays out of Git (it lives under data/derived/cache/).
Turn the cache off for an experiment with `"use_cache": false` in the setup (for example to time the real model).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from functools import partial
from pathlib import Path

import diskcache
import numpy as np

DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "data" / "derived" / "cache"
SIZE_LIMIT = 1_000_000_000            # bytes per namespace; diskcache evicts the least recently used entries beyond it


def make_key(*parts) -> str:
    """A fixed-length fingerprint of everything that influences the result."""
    blob = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class DiskCache:
    """One diskcache store per namespace (a sub-folder each), behind a small get/put interface.

    ttl_days: entries expire after this long (None = never). Hit and miss counters are reset when a store is opened, so
    they describe this process only."""

    def __init__(self, path: Path | str = DEFAULT_CACHE, size_limit: int = SIZE_LIMIT, ttl_days: float | None = None):
        self.path, self.size_limit = Path(path), size_limit
        self.ttl = ttl_days * 86400 if ttl_days else None
        self._stores: dict[str, diskcache.Cache] = {}

    def _store(self, namespace: str) -> diskcache.Cache:
        if namespace not in self._stores:
            store = diskcache.Cache(str(self.path / namespace), size_limit=self.size_limit)
            store.stats(enable=True, reset=True)
            self._stores[namespace] = store
        return self._stores[namespace]

    def get(self, namespace: str, key: str):
        """The stored value, or None when there is none."""
        return self._store(namespace).get(key)

    def put(self, namespace: str, key: str, value) -> None:
        self._store(namespace).set(key, value, expire=self.ttl)

    def counts(self) -> dict[str, dict[str, int]]:
        """Hits and misses since this process opened each store."""
        return {ns: {"hits": hits, "misses": misses} for ns, store in sorted(self._stores.items())
                for hits, misses in [store.stats()]}

    def _namespaces(self) -> list[str]:
        return sorted(p.name for p in self.path.iterdir() if (p / "cache.db").exists()) if self.path.exists() else []

    def stats(self) -> dict[str, dict]:
        """Entries and size per namespace that holds anything."""
        found = {}
        for ns in self._namespaces():
            store = self._store(ns)
            if len(store):
                found[ns] = {"entries": len(store), "megabytes": round(store.volume() / 1e6, 2)}
        return found

    def clear(self, namespace: str | None = None) -> int:
        """Remove everything (or one namespace). Returns how many entries went."""
        names = [namespace] if namespace else self._namespaces()
        return sum(self._store(ns).clear() for ns in names)


_default: DiskCache | None = None


def default_cache() -> DiskCache:
    """One shared cache per process, so every wrapper counts into the same totals."""
    global _default
    if _default is None:
        _default = DiskCache()
    return _default


class CachedChat:
    """Wraps a chat function (like OllamaChat). Same call, plus: identical requests are answered from the cache.

    `last_stats` says whether the last call was a hit (`cache_hit`), how long it really took (`total_ms`) and, for a
    hit, how long the model took originally (`original_total_ms`), so traces never pass off a cached reply as fast model."""

    def __init__(self, chat, cache: DiskCache):
        self.chat, self.cache = chat, cache
        self.last_stats: dict = {}

    def __getattr__(self, name):                       # model, timeout... read through to the wrapped chat
        return getattr(self.chat, name)

    def __call__(self, messages: list[dict], schema: dict | None = None) -> str:
        temperature = getattr(self.chat, "temperature", 0.0)
        key = make_key(getattr(self.chat, "model", ""), temperature, getattr(self.chat, "max_tokens", None),
                       messages, schema)
        cacheable = temperature == 0
        started = time.perf_counter()
        if cacheable:
            hit = self.cache.get("chat", key)
            if hit is not None:
                self.last_stats = {**hit["stats"], "cache_hit": True, "original_total_ms": hit["stats"].get("total_ms"),
                                   "total_ms": round((time.perf_counter() - started) * 1000, 2)}
                return hit["reply"]
        reply = self.chat(messages, schema=schema) if schema is not None else self.chat(messages)
        stats = dict(getattr(self.chat, "last_stats", {}) or {})
        if cacheable and reply:
            self.cache.put("chat", key, {"reply": reply, "stats": stats})
        self.last_stats = {**stats, "cache_hit": False}
        return reply


class CachedEmbed:
    """Wraps an embedder (texts -> array). Each distinct text is embedded once per model, however often it recurs."""

    def __init__(self, embed, cache: DiskCache, model: str):
        self.embed, self.cache, self.model = embed, cache, model

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [make_key(self.model, t) for t in texts]
        found = {k: self.cache.get("embed", k) for k in dict.fromkeys(keys)}
        missing = list(dict.fromkeys(t for t, k in zip(texts, keys) if found[k] is None))
        if missing:
            for text, vector in zip(missing, self.embed(missing)):
                vector = [float(x) for x in vector]
                found[make_key(self.model, text)] = vector
                self.cache.put("embed", make_key(self.model, text), vector)
        return np.array([found[k] for k in keys], dtype=np.float32)


def make_chat(setup, cache: DiskCache | None = None):
    """The model that answers, grades and rewrites for this setup: cached unless the setup turns the cache off."""
    from rag.generate import OllamaChat
    chat = OllamaChat.from_setup(setup)
    return CachedChat(chat, cache or default_cache()) if setup.use_cache else chat


def make_embed(setup, cache: DiskCache | None = None):
    """The query embedder for this setup, cached unless the setup turns the cache off."""
    from rag.embed import ollama_embed
    base = partial(ollama_embed, model=setup.embedding_model)
    return CachedEmbed(base, cache or default_cache(), setup.embedding_model) if setup.use_cache else base


def report(counts: dict[str, dict[str, int]]) -> str:
    """One line for the end of a run: how many calls were answered from the cache."""
    parts = []
    for ns, c in counts.items():
        total = c["hits"] + c["misses"]
        parts.append(f"{ns}: {c['hits']} of {total} from cache ({c['hits'] / total:.0%})" if total else f"{ns}: no calls")
    return "cache  " + "; ".join(parts) if parts else "cache  not used"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    command = args[0] if args else "stats"
    cache = DiskCache()
    if command == "stats":
        stats = cache.stats()
        if not stats:
            print("the cache is empty")
        for ns, s in stats.items():
            print(f"{ns:<6} {s['entries']:>6} entries  {s['megabytes']:>7} MB")
        print(f"folder: data/derived/{cache.path.name} (kept out of Git)")
        return 0
    if command == "clear":
        removed = cache.clear(args[1] if len(args) > 1 else None)
        print(f"removed {removed} entries")
        return 0
    print("usage: python -m rag.cache stats | clear [chat|embed]")
    return 1


if __name__ == "__main__":
    sys.exit(main())

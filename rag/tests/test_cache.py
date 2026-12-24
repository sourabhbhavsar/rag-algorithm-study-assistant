import numpy as np

from rag.cache import CachedChat, CachedEmbed, DiskCache, make_chat, make_embed, make_key, report
from rag.setups import Setup

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]


class FakeModel:
    """A chat function that counts how often it is really called."""

    def __init__(self, temperature=0.0, model="m", max_tokens=100):
        self.temperature, self.model, self.max_tokens = temperature, model, max_tokens
        self.calls, self.last_stats = 0, {}

    def __call__(self, messages, schema=None):
        self.calls += 1
        self.last_stats = {"model": self.model, "total_ms": 1234.0, "output_tokens": 7}
        return f"reply {self.calls}"


def test_the_key_depends_on_every_input_and_nothing_else():
    assert make_key("m", 0.0, [{"a": 1}], None) == make_key("m", 0.0, [{"a": 1}], None)
    assert make_key("m", 0.0, [{"a": 1}], None) != make_key("m", 0.0, [{"a": 2}], None)
    assert make_key({"a": 1, "b": 2}) == make_key({"b": 2, "a": 1})          # dict order does not matter


def test_disk_cache_roundtrip_counts_and_clear(tmp_path):
    cache = DiskCache(tmp_path / "c.sqlite")
    assert cache.get("chat", "k") is None
    cache.put("chat", "k", {"reply": "hi"})
    assert cache.get("chat", "k") == {"reply": "hi"} and cache.get("embed", "k") is None      # namespaces are separate
    assert cache.counts() == {"chat": {"hits": 1, "misses": 1}, "embed": {"hits": 0, "misses": 1}}
    assert cache.stats()["chat"]["entries"] == 1
    assert cache.clear("chat") == 1 and cache.get("chat", "k") is None


def test_entries_can_expire(tmp_path):
    import time
    cache = DiskCache(tmp_path / "c", ttl_days=1e-7)                # about nine milliseconds
    cache.put("chat", "k", {"reply": "hi"})
    time.sleep(0.05)
    assert cache.get("chat", "k") is None


def test_the_cache_survives_a_restart(tmp_path):
    DiskCache(tmp_path / "c.sqlite").put("chat", "k", [1, 2])
    assert DiskCache(tmp_path / "c.sqlite").get("chat", "k") == [1, 2]


def test_an_identical_request_is_answered_from_the_cache_and_says_so(tmp_path):
    model, cache = FakeModel(), DiskCache(tmp_path / "c.sqlite")
    chat = CachedChat(model, cache)
    first, second = chat(MESSAGES), chat(MESSAGES)
    assert first == second == "reply 1" and model.calls == 1
    assert chat.last_stats["cache_hit"] is True and chat.last_stats["original_total_ms"] == 1234.0
    assert chat.last_stats["total_ms"] < 1234.0                    # the real, tiny time: not the model's


def test_a_miss_is_marked_and_passes_the_models_own_stats_through(tmp_path):
    chat = CachedChat(FakeModel(), DiskCache(tmp_path / "c.sqlite"))
    chat(MESSAGES)
    assert chat.last_stats["cache_hit"] is False and chat.last_stats["output_tokens"] == 7


def test_changing_the_prompt_the_schema_the_model_or_the_cap_misses_instead_of_going_stale(tmp_path):
    cache, model = DiskCache(tmp_path / "c.sqlite"), FakeModel()
    CachedChat(model, cache)(MESSAGES)
    CachedChat(model, cache)([*MESSAGES, {"role": "user", "content": "more"}])        # different passages or question
    CachedChat(model, cache)(MESSAGES, schema={"type": "object"})                     # different output shape
    CachedChat(FakeModel(model="other"), cache)(MESSAGES)                             # different model
    CachedChat(FakeModel(max_tokens=5), cache)(MESSAGES)                              # different length cap
    assert cache.counts()["chat"] == {"hits": 0, "misses": 5}


def test_a_random_model_is_never_cached(tmp_path):
    model, cache = FakeModel(temperature=0.7), DiskCache(tmp_path / "c.sqlite")
    chat = CachedChat(model, cache)
    assert chat(MESSAGES) == "reply 1" and chat(MESSAGES) == "reply 2" and model.calls == 2
    assert cache.stats() == {}


def test_a_failed_call_is_not_cached(tmp_path):
    class Flaky(FakeModel):
        def __call__(self, messages, schema=None):
            raise RuntimeError("down")

    cache = DiskCache(tmp_path / "c.sqlite")
    try:
        CachedChat(Flaky(), cache)(MESSAGES)
    except RuntimeError:
        pass
    assert cache.stats() == {}


def test_a_plain_function_without_a_schema_parameter_still_works(tmp_path):
    chat = CachedChat(lambda messages: "plain", DiskCache(tmp_path / "c.sqlite"))
    assert chat(MESSAGES) == "plain"


def test_embeddings_are_computed_once_per_text_and_batched(tmp_path):
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return np.array([[float(len(t)), 1.0] for t in texts], dtype=np.float32)

    cached = CachedEmbed(embed, DiskCache(tmp_path / "c.sqlite"), "nomic")
    first = cached(["aa", "bbb", "aa"])
    assert first.shape == (3, 2) and calls == [["aa", "bbb"]]            # the duplicate is embedded once
    again = cached(["bbb", "c"])
    assert calls[-1] == ["c"] and again[0].tolist() == [3.0, 1.0]        # only the new text goes to the model
    assert first.dtype == np.float32


def test_the_embedding_model_is_part_of_the_key(tmp_path):
    cache, seen = DiskCache(tmp_path / "c.sqlite"), []

    def embed(texts):
        seen.append(1)
        return np.zeros((len(texts), 2), dtype=np.float32)

    CachedEmbed(embed, cache, "model-a")(["x"])
    CachedEmbed(embed, cache, "model-b")(["x"])
    assert len(seen) == 2


def test_the_setup_decides_whether_the_cache_is_used(tmp_path):
    cache = DiskCache(tmp_path / "c.sqlite")
    assert isinstance(make_chat(Setup(name="t"), cache), CachedChat)
    assert not isinstance(make_chat(Setup(name="t", use_cache=False), cache), CachedChat)
    assert isinstance(make_embed(Setup(name="t"), cache), CachedEmbed)
    assert not isinstance(make_embed(Setup(name="t", use_cache=False), cache), CachedEmbed)


def test_the_run_report_gives_hit_rates():
    assert report({"chat": {"hits": 3, "misses": 1}}) == "cache  chat: 3 of 4 from cache (75%)"
    assert report({}) == "cache  not used"

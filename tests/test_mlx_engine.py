from __future__ import annotations

import json
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from assistant.models import mlx_engine
from assistant.models.mlx_engine import (
    MlxEngine,
    MlxEnginePool,
    _common_prefix_len,
    _messages_for_template,
    _normalize_message_shape,
    _render_prompt,
)
from assistant.models.mlx_audio import MlxAudioBackend
from assistant.models.mlx_embeddings import MlxEmbeddingBackend
from assistant.models.mlx_video import MlxVideoBackend
from assistant.models.mlx_vlm import MlxVLMBackend


class FakeEngine:
    def __init__(self, tag: str):
        self.tag = tag


def _pool(max_loaded: int, pinned=None):
    calls: list[str] = []

    def loader(path: Path, forced_kind: str | None = None) -> FakeEngine:
        calls.append(str(path))
        return FakeEngine(str(path))

    return MlxEnginePool(max_loaded=max_loaded, loader=loader, pinned=pinned), calls


async def test_acquire_loads_once_then_reuses():
    pool, calls = _pool(max_loaded=2)
    a1 = await pool.acquire("a", Path("/m/a"))
    a2 = await pool.acquire("a", Path("/m/a"))
    assert a1 is a2  # reused, not reloaded
    assert calls == ["/m/a"]
    assert pool.loaded_ids() == ["a"]


async def test_lru_eviction_when_over_budget():
    pool, _ = _pool(max_loaded=2)
    await pool.acquire("a", Path("/a"))
    await pool.acquire("b", Path("/b"))
    await pool.acquire("c", Path("/c"))  # evicts LRU "a"
    assert set(pool.loaded_ids()) == {"b", "c"}
    assert not pool.is_loaded("a")


async def test_reacquire_marks_most_recently_used():
    pool, _ = _pool(max_loaded=2)
    await pool.acquire("a", Path("/a"))
    await pool.acquire("b", Path("/b"))
    await pool.acquire("a", Path("/a"))  # "a" becomes MRU, "b" now LRU
    await pool.acquire("c", Path("/c"))  # evicts "b"
    assert set(pool.loaded_ids()) == {"a", "c"}


async def test_pinned_model_is_not_evicted():
    pool, _ = _pool(max_loaded=1, pinned={"a"})
    await pool.acquire("a", Path("/a"))
    await pool.acquire("b", Path("/b"))  # cannot evict pinned "a" -> exceeds budget
    assert pool.is_loaded("a")
    assert pool.is_loaded("b")


async def test_unload_reports_whether_present():
    pool, _ = _pool(max_loaded=2)
    await pool.acquire("a", Path("/a"))
    assert await pool.unload("a") is True
    assert await pool.unload("a") is False
    assert pool.loaded_ids() == []


async def test_unload_releases_mlx_memory(monkeypatch):
    # Unloading must clear MLX's Metal buffer cache, not just drop the dict ref —
    # otherwise unified memory isn't returned. A no-op unload must NOT pay that cost.
    calls = {"n": 0}
    monkeypatch.setattr(
        mlx_engine, "_release_mlx_memory", lambda: calls.__setitem__("n", calls["n"] + 1)
    )
    pool, _ = _pool(max_loaded=2)
    await pool.acquire("a", Path("/a"))
    await pool.unload("a")
    assert calls["n"] == 1
    await pool.unload("a")  # already gone — nothing to release
    assert calls["n"] == 1


async def test_eviction_releases_mlx_memory(monkeypatch):
    # Eviction during acquire leaks the same way unless it clears the cache too.
    calls = {"n": 0}
    monkeypatch.setattr(
        mlx_engine, "_release_mlx_memory", lambda: calls.__setitem__("n", calls["n"] + 1)
    )
    pool, _ = _pool(max_loaded=1)
    await pool.acquire("a", Path("/a"))
    await pool.acquire("b", Path("/b"))  # evicts "a"
    assert calls["n"] >= 1


async def test_engine_gets_dedicated_thread_for_its_lifetime():
    # mlx-vlm binds a GPU stream to the thread a model is LOADED on; generating anywhere else
    # raises "There is no Stream(gpu, N) in current thread". The pool therefore owns one
    # single-thread executor per engine: the load runs on it, and executor_for() hands the
    # same thread to generation. Unloading tears it down.
    import threading

    load_threads: dict[str, int] = {}

    def loader(path: Path, forced_kind: str | None = None) -> FakeEngine:
        load_threads[str(path)] = threading.get_ident()
        return FakeEngine(str(path))

    pool = MlxEnginePool(max_loaded=2, loader=loader)
    await pool.acquire("a", Path("/a"))
    executor = pool.executor_for("a")
    assert executor is not None
    gen_thread = executor.submit(threading.get_ident).result()
    assert gen_thread == load_threads["/a"]  # generation lands on the load thread
    await pool.unload("a")
    assert pool.executor_for("a") is None  # torn down with the engine


async def test_no_count_cap_keeps_models_resident_under_ceiling(tmp_path):
    # max_loaded=0 disables count-based eviction: residency is governed by the memory ceiling
    # alone, so several models that fit stay resident (no reload thrash between switches).
    pool = MlxEnginePool(
        max_loaded=0, loader=lambda p, _k=None: FakeEngine(str(p)), mem_ceiling_bytes=10**9
    )
    for name in ("a", "b", "c"):
        d = tmp_path / name
        d.mkdir()
        (d / "w.safetensors").write_bytes(b"\x00" * 100)  # ~100B each, far under ceiling
        await pool.acquire(name, d)
    assert set(pool.loaded_ids()) == {"a", "b", "c"}  # nothing evicted


async def test_no_count_cap_without_ceiling_falls_back_to_one():
    # Uncapped count + no memory ceiling would be unbounded on a machine whose RAM we couldn't
    # detect — the failsafe restores the old single-model behaviour.
    pool = MlxEnginePool(max_loaded=0, loader=lambda p, _k=None: FakeEngine(str(p)))
    await pool.acquire("a", Path("/a"))
    await pool.acquire("b", Path("/b"))
    assert pool.loaded_ids() == ["b"]


async def test_headroom_is_zero_when_count_cap_full(tmp_path):
    # Prefetch asks headroom_bytes() "can another model come in WITHOUT evicting?". A full
    # count cap means the next load evicts regardless of free bytes — so the answer must be 0,
    # or the prefetcher would evict a model that may be mid-generation.
    d = tmp_path / "a"
    d.mkdir()
    (d / "w.safetensors").write_bytes(b"\x00" * 100)
    capped = MlxEnginePool(
        max_loaded=1, loader=lambda p, _k=None: FakeEngine("x"), mem_ceiling_bytes=10**9
    )
    await capped.acquire("a", d)
    assert capped.headroom_bytes() == 0

    uncapped = MlxEnginePool(
        max_loaded=0, loader=lambda p, _k=None: FakeEngine("x"), mem_ceiling_bytes=10**9
    )
    await uncapped.acquire("a", d)
    # Ceiling minus what the resident model actually costs — weights plus the working memory
    # generation will need, not the bare weight estimate (which is what OOM-killed the backend).
    assert uncapped.headroom_bytes() == 10**9 - 120


async def test_admission_budgets_working_memory_not_just_weights(tmp_path, monkeypatch):
    # The real incident, scaled down: three models whose WEIGHTS sum to 114 under a 124 ceiling
    # were all admitted, then the first decode OOM-killed the backend. Booking weights alone is
    # the bug — generation needs room too, so the third load must evict rather than "fit".
    monkeypatch.setattr(mlx_engine, "_active_memory_bytes", lambda: None)  # other tests' arrays
    pool = MlxEnginePool(
        max_loaded=0, loader=lambda p, _k=None: FakeEngine(str(p)), mem_ceiling_bytes=124
    )
    for name, weights in (("big", 66), ("mid", 16), ("last", 32)):
        d = tmp_path / name
        d.mkdir()
        (d / "w.safetensors").write_bytes(b"\x00" * weights)
        await pool.acquire(name, d)
    assert "last" in pool.loaded_ids()
    assert "big" not in pool.loaded_ids()  # LRU evicted to make honest room


async def test_measured_working_memory_replaces_the_cold_start_guess(tmp_path):
    # Once a model has generated, the pool knows its real working memory and must budget that
    # instead of the coarse multiplier — otherwise a model that barely uses a KV cache stays
    # penalised forever (and one that uses a huge one stays under-booked).
    d = tmp_path / "a"
    d.mkdir()
    (d / "w.safetensors").write_bytes(b"\x00" * 100)
    pool = MlxEnginePool(
        max_loaded=0, loader=lambda p, _k=None: FakeEngine("x"), mem_ceiling_bytes=10**9
    )
    await pool.acquire("a", d)
    assert pool.headroom_bytes() == 10**9 - 120  # cold-start guess: 100 * 1.2

    pool.record_working_memory("a", 5)  # observed: this model barely allocates
    assert pool.headroom_bytes() == 10**9 - 105


def test_retire_executor_clears_the_compile_cache_as_the_threads_last_job(monkeypatch):
    # The crash this prevents: a model thread exiting runs MLX's thread-local CompilerCache
    # destructor with no GIL, while the event loop is inside _release_mlx_memory's gc.collect().
    # Clearing must happen ON that thread, AFTER any in-flight generation, and must not block the
    # caller (the event loop holds the pool lock here).
    import threading
    from concurrent.futures import ThreadPoolExecutor

    order: list[str] = []
    monkeypatch.setattr(mlx_engine, "_compile_cache_clear", lambda: order.append("clear"))
    ex = ThreadPoolExecutor(max_workers=1)
    started = threading.Event()

    def generation():
        started.wait(2)
        order.append("generation")

    ex.submit(generation)
    started.set()
    mlx_engine._retire_executor(ex)
    ex.shutdown(wait=True)  # let the queue drain so we can see the final order
    assert order == ["generation", "clear"]  # queued behind the turn, never before it


def test_retire_executor_plain_shutdown_when_mlx_is_absent(monkeypatch):
    # No MLX means nothing was ever compiled on the thread — and taking the immortal path here
    # would leak a thread per model in every test run and on every non-MLX machine.
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(mlx_engine, "_compile_cache_clear", None)
    monkeypatch.setattr(mlx_engine, "_mlx_importable", lambda: False)
    before = len(mlx_engine._immortal_executors)
    ex = ThreadPoolExecutor(max_workers=1)
    mlx_engine._retire_executor(ex)
    assert len(mlx_engine._immortal_executors) == before  # not leaked
    assert ex._shutdown


def test_retire_executor_keeps_the_thread_alive_when_it_cannot_clear(monkeypatch):
    # MLX is loaded but the symbol is gone (a future version renamed it). Letting the thread exit
    # would risk the segfault, so we deliberately leak it: an idle thread beats a dead backend.
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(mlx_engine, "_compile_cache_clear", None)
    monkeypatch.setattr(mlx_engine, "_mlx_importable", lambda: True)
    before = len(mlx_engine._immortal_executors)
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        mlx_engine._retire_executor(ex)
        assert len(mlx_engine._immortal_executors) == before + 1
        assert not ex._shutdown  # never shut down => the thread never exits
    finally:
        mlx_engine._immortal_executors.clear()
        ex.shutdown(wait=False)


async def test_admission_counts_memory_an_evicted_model_has_not_returned(tmp_path, monkeypatch):
    # _drop can't wait for an in-flight generation to release its engine, so the books can read
    # "free" while those weights are still physically resident. Admitting on the books alone
    # stacked a new model on memory that never left — a fusion panel evicted a 70GB judge, loaded
    # 79GB a second later, and the OS killed the backend.
    monkeypatch.setattr(mlx_engine, "_active_memory_bytes", lambda: None)  # other tests' arrays
    for name, size in (("resident", 60), ("incoming", 50)):
        d = tmp_path / name
        d.mkdir()
        (d / "w.safetensors").write_bytes(b"\x00" * size)
    pool = MlxEnginePool(
        max_loaded=1, loader=lambda p, _k=None: FakeEngine(str(p)), mem_ceiling_bytes=100
    )
    await pool.acquire("resident", tmp_path / "resident")
    # The eviction below will drop `resident` from the books, but MLX still reports its weights
    # as held (its generation hasn't finished). On the books alone the incoming model costs
    # 50*1.2 = 60 against an empty pool and would sail in; counting the 60 that never came back
    # puts it at 120 over a 100 ceiling.
    monkeypatch.setattr(mlx_engine, "_active_memory_bytes", lambda: 60)
    with pytest.raises(mlx_engine.ModelAdmissionError) as err:
        await pool.acquire("incoming", tmp_path / "incoming")
    assert "just evicted" in str(err.value)  # names the real cause, not "pinned models"


async def test_admission_bytes_is_the_policy_the_gate_enforces(tmp_path):
    # The fusion scheduler sizes prefetches with this number; when it disagrees with the gate it
    # under-books every load by the working-memory reserve and prefetches into room that is not
    # there. Same input must give the same answer on both sides.
    pool = MlxEnginePool(max_loaded=0, loader=lambda p, _k=None: FakeEngine("x"))
    assert pool.admission_bytes("m", 100) == 120  # cold start: the 1.2 factor
    pool.record_working_memory("m", 5)
    assert pool.admission_bytes("m", 100) == 105  # measured working memory wins


async def test_resident_acquire_is_not_blocked_by_an_inflight_load():
    # The overlap that makes fusion prefetch worthwhile: while model B loads in the background
    # (holding the pool lock for the whole load), an already-resident model A must still be
    # acquirable instantly — otherwise A's generation queues behind B's load and the "overlap"
    # is actually serialization.
    import asyncio
    import threading
    import time

    gate = threading.Event()

    def loader(path: Path, forced_kind: str | None = None) -> FakeEngine:
        if str(path) == "/slow":
            gate.wait(5)  # hold the pool lock like a real multi-second load
        return FakeEngine(str(path))

    pool = MlxEnginePool(max_loaded=2, loader=loader)
    await pool.acquire("a", Path("/a"))
    slow = asyncio.ensure_future(pool.acquire("slow", Path("/slow")))
    await asyncio.sleep(0.05)  # the slow load is now in flight, lock held
    t0 = time.monotonic()
    engine = await pool.acquire("a", Path("/a"))
    elapsed = time.monotonic() - t0
    gate.set()
    await slow
    assert isinstance(engine, FakeEngine)
    assert elapsed < 0.5  # fast path — did not wait out the slow load


# --- chat-template tool_calls rendering (the "web search just fails" root cause) ---


def _msg_with_args(arguments):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "web_search", "arguments": arguments}}
        ],
    }


def _items_templater(messages, tools=None, add_generation_prompt=True, tokenize=False):
    """Mimics a Qwen3.x template: it iterates each tool call's arguments with jinja
    ``| items``, which raises on a string and only accepts a mapping."""
    for m in messages:
        for tc in m.get("tool_calls") or []:
            if not isinstance(tc["function"]["arguments"], dict):
                raise TypeError("Can only get item pairs from a mapping.")
    return "RENDERED"


def test_messages_for_template_parses_string_args_to_dict():
    msgs = [_msg_with_args(json.dumps({"query": "lua http"}))]
    out = _messages_for_template(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"query": "lua http"}
    # Copy-on-write: the persisted history stays string-typed (OpenAI wire format).
    assert isinstance(msgs[0]["tool_calls"][0]["function"]["arguments"], str)


def test_messages_for_template_preserves_unparseable_args():
    msgs = [_msg_with_args("not json")]
    out = _messages_for_template(msgs)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == "not json"


def test_messages_for_template_lifts_reasoning_the_prompt_opened():
    # Qwen3.x's template ends its generation prompt with a bare `<think>`, so the reply carries
    # only the closing tag. Left in `content`, that scratchpad is replayed as prose on every
    # later render — the template can only drop reasoning it finds in `reasoning_content`.
    msgs = [{"role": "assistant", "content": "weighing the options</think>\n\nUse the second."}]
    out = _messages_for_template(msgs)
    assert out[0]["content"] == "Use the second."
    assert out[0]["reasoning_content"] == "weighing the options"
    assert msgs[0]["content"].startswith("weighing")  # copy-on-write, as above


def test_messages_for_template_leaves_a_properly_opened_block_alone():
    # The pre-opened case is recognised by the *absence* of an opener. A model that emits both
    # tags is the ordinary path and must not be split by this branch.
    msgs = [{"role": "assistant", "content": "<think>a</think>b"}]
    assert _messages_for_template(msgs)[0]["content"] == "<think>a</think>b"


def test_render_prompt_forwards_template_kwargs():
    # Fusion disables thinking via the chat template (Qwen3.x `enable_thinking=False` swaps the
    # open `<think>` for an empty block). The kwargs must reach the templater on BOTH paths —
    # with tools and on the no-tools fallback — or the judge silently reverts to leaking
    # untagged reasoning as its entire answer.
    seen: list[dict] = []

    def templater(messages, tools=None, add_generation_prompt=True, tokenize=False, **kw):
        seen.append(kw)
        return "P"

    _render_prompt(templater, [{"role": "user", "content": "q"}], None,
                   {"enable_thinking": False})
    assert seen[-1] == {"enable_thinking": False}

    def fallback_templater(messages, tools=None, add_generation_prompt=True, tokenize=False, **kw):
        if tools is not None:
            raise TypeError("got an unexpected keyword argument 'tools'")
        seen.append(kw)
        return "P"

    _render_prompt(fallback_templater, [{"role": "user", "content": "q"}], [{"function": {}}],
                   {"enable_thinking": False})
    assert seen[-1] == {"enable_thinking": False}


def test_render_prompt_normalizes_for_items_template():
    # The actual bug: string args + an `| items` template = TypeError. Normalisation fixes it.
    msgs = [_msg_with_args(json.dumps({"query": "lua http"}))]
    assert _render_prompt(_items_templater, msgs, tools=[{"x": 1}]) == "RENDERED"


def test_render_prompt_falls_back_when_tokenizer_rejects_tools_kwarg():
    def picky(messages, add_generation_prompt=True, tokenize=False):  # no `tools` param
        return "RENDERED"

    # First call passes tools= -> TypeError mentioning 'tools' -> retried without it.
    assert _render_prompt(picky, [_msg_with_args("{}")], tools=[{"x": 1}]) == "RENDERED"


def test_render_prompt_surfaces_real_template_error():
    def always_fail(messages, tools=None, add_generation_prompt=True, tokenize=False):
        raise TypeError("Can only get item pairs from a mapping.")

    # A template error unrelated to the tools kwarg must NOT be swallowed by a no-tools retry.
    # After the shape-normalisation retry ALSO fails, the ORIGINAL error is what surfaces.
    with pytest.raises(TypeError, match="mapping"):
        _render_prompt(always_fail, [_msg_with_args("{}")], tools=[{"x": 1}])


class _TemplateReject(Exception):
    """Stands in for jinja2's TemplateError raised from inside a strict chat template."""


# Claude Code produces these shapes; strict templates reject them and the panel member was skipped.
_CC_SHAPE = [
    {"role": "system", "content": "You are Claude Code."},
    {"role": "user", "content": "read a.py"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function",
         "function": {"name": "read_file", "arguments": {"path": "a.py"}}}]},
    {"role": "tool", "content": "file contents"},
    {"role": "user", "content": "now edit it"},
    {"role": "system", "content": "<system-reminder> stay on task"},
    {"role": "user", "content": "go"},
]


def _alternation_strict(messages, tools=None, add_generation_prompt=True, tokenize=False):
    """Mixtral: only user/assistant, and roles must strictly alternate."""
    prev = None
    for m in messages:
        role = m["role"]
        if role not in ("user", "assistant", "system"):
            raise _TemplateReject("Conversation roles must alternate user/assistant/…")
        if role == "system":
            continue
        if role == prev:
            raise _TemplateReject("Conversation roles must alternate user/assistant/…")
        prev = role
    return "RENDERED"


def _system_first_strict(messages, tools=None, add_generation_prompt=True, tokenize=False):
    """Qwen3.x: a system message may appear only at index 0."""
    for i, m in enumerate(messages):
        if m["role"] == "system" and i != 0:
            raise _TemplateReject("System message must be at the beginning of the conversation.")
    return "RENDERED"


def test_render_prompt_normalizes_for_alternation_strict_template():
    # Mixtral-class crash ("roles must alternate"): tool role + consecutive users. Normalisation
    # folds the tool result in and merges consecutive turns so the retry renders.
    assert _render_prompt(_alternation_strict, _CC_SHAPE, tools=None) == "RENDERED"


def test_render_prompt_normalizes_for_system_first_strict_template():
    # Qwen3.x crash ("system must be at the beginning"): the mid-conversation <system-reminder>
    # gets hoisted/merged into the single leading system message.
    assert _render_prompt(_system_first_strict, _CC_SHAPE, tools=None) == "RENDERED"


def test_fb20261228c_a_late_system_message_does_not_cost_the_tool_structure():
    # Claude Code puts a system message after the first user turn of every conversation. Rewriting
    # the whole list for it turned each earlier tool call into prose like "[called: Read(...)]",
    # so a model with real tool slots never saw its own calls again.
    seen: list[list[dict]] = []

    def system_first(messages, tools=None, add_generation_prompt=True, tokenize=False):
        _system_first_strict(messages)
        seen.append(messages)
        return "RENDERED"

    _render_prompt(system_first, _CC_SHAPE, tools=[{"type": "function"}])
    (rendered,) = seen
    assert any(m.get("tool_calls") for m in rendered)
    assert any(m["role"] == "tool" for m in rendered)
    late = next(i for i, m in enumerate(_CC_SHAPE) if i and m["role"] == "system")
    assert rendered[late]["role"] == "user"
    assert "stay on task" in rendered[late]["content"]


def test_a_new_late_system_message_leaves_the_cached_prefix_alone():
    # Hoisted into the first message it would change the head of the prompt, and every token
    # after it would be prefilled again.
    def render(messages, tools=None, add_generation_prompt=True, tokenize=False):
        _system_first_strict(messages)
        return "".join(f"<{m['role']}>{m['content']}" for m in messages)

    before = _render_prompt(render, _CC_SHAPE, tools=None)
    after = _render_prompt(
        render, [*_CC_SHAPE, {"role": "system", "content": "new reminder"}], tools=None)
    assert after.startswith(before) and "new reminder" in after[len(before):]


def test_render_prompt_does_not_normalize_when_template_accepts_shape():
    # A tool-aware template that renders the original must keep the EXACT (structured) messages —
    # normalisation is a failure-path-only fallback and must never touch the happy path.
    seen: list[list[dict]] = []

    def tolerant(messages, tools=None, add_generation_prompt=True, tokenize=False):
        seen.append(messages)
        return "OK"

    assert _render_prompt(tolerant, _CC_SHAPE, tools=None) == "OK"
    assert len(seen) == 1  # rendered once, no retry
    assert any(m.get("tool_calls") for m in seen[0])  # tool structure preserved, not flattened


def test_normalize_message_shape_hoists_system_folds_tools_merges_turns():
    out = _normalize_message_shape(_CC_SHAPE)
    # Exactly one system message, and it leads.
    assert out[0]["role"] == "system"
    assert [m["role"] for m in out].count("system") == 1
    assert "stay on task" in out[0]["content"]  # mid-list system merged in
    # Only user/assistant after the system, strictly alternating.
    roles = [m["role"] for m in out[1:]]
    assert all(r in ("user", "assistant") for r in roles)
    assert all(a != b for a, b in zip(roles, roles[1:]))
    # The tool call survives as text on the assistant turn; the tool result folded into a user turn.
    assert any("[called: read_file(" in m["content"] for m in out if m["role"] == "assistant")
    assert any("file contents" in m["content"] for m in out if m["role"] == "user")


def test_normalize_message_shape_noop_shape_is_unchanged():
    # A list that already satisfies the strict rules round-trips to the same content.
    clean = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    assert _normalize_message_shape(clean) == clean


# --- prompt/KV cache reuse across turns (B) ---


def test_common_prefix_len():
    assert _common_prefix_len([1, 2, 3], [1, 2, 9]) == 2
    assert _common_prefix_len([1, 2], [1, 2, 3]) == 2  # shorter bounds it
    assert _common_prefix_len([], [1]) == 0
    assert _common_prefix_len([5, 6], [7, 8]) == 0


class _StubTok:
    """A tokenizer whose encode() returns a settable id list, so a test can script two turns'
    prompts and control the prefix overlap between them."""

    bos_token = None

    def __init__(self, ids):
        self.ids = list(ids)

    def apply_chat_template(self, messages, tools=None, add_generation_prompt=True,
                            tokenize=False, **kw):
        return "RENDERED"

    def encode(self, text, add_special_tokens=True):
        return list(self.ids)


class _FakeCache:
    """Distinguishable stand-in for an mlx-lm prompt cache (identity is what the tests check)."""


def _banked(eng) -> list[tuple[list[int], object]]:
    """The engine's banked (ids, cache) pairs, oldest first."""
    return list(eng._caches._entries)


def _install_mlx(monkeypatch, *, script, trim_result=None, raise_after=None):
    """Stub mlx_lm.stream_generate + the cache helpers (the real package can't import in CI). Records
    each stream_generate call's (prompt, cache) so a test can assert what got prefilled and reused."""
    calls: list[dict] = []

    def stream_generate(model, tokenizer, prompt, max_tokens=256, prompt_cache=None, **kw):
        calls.append({"prompt": list(prompt), "cache": prompt_cache, "max_tokens": max_tokens})
        for i, (tid, text) in enumerate(script):
            if raise_after is not None and i == raise_after:
                raise RuntimeError("boom")
            yield types.SimpleNamespace(token=tid, text=text)

    def make_prompt_cache(model, max_kv_size=None):
        return _FakeCache()

    def trim_prompt_cache(cache, n):
        return n if trim_result is None else trim_result

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.stream_generate = stream_generate
    models = types.ModuleType("mlx_lm.models")
    cache_mod = types.ModuleType("mlx_lm.models.cache")
    cache_mod.make_prompt_cache = make_prompt_cache
    cache_mod.trim_prompt_cache = trim_prompt_cache
    models.cache = cache_mod
    mlx_lm.models = models
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.models", models)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", cache_mod)
    return calls


class _StubRotating:
    pass


class _StubKV:
    pass


def test_new_prompt_cache_swaps_rotating_entries_for_trimmable_ones(monkeypatch):
    # A RotatingKVCache reports itself untrimmable once its ring wraps, and trim_prompt_cache is
    # all-or-nothing — so one sliding layer forces a full re-prefill on every single turn (measured
    # on gpt-oss: 45 generations, cached=0 on all of them). Swapping those entries for plain
    # KVCache is what makes prefix reuse possible at all.
    _install_mlx(monkeypatch, script=[(1, "a")])
    cache_mod = sys.modules["mlx_lm.models.cache"]
    cache_mod.RotatingKVCache = _StubRotating
    cache_mod.KVCache = _StubKV
    layers = [_StubKV(), _StubRotating(), _StubKV(), _StubRotating()]  # gpt-oss's alternation
    cache_mod.make_prompt_cache = lambda model, max_kv_size=None: list(layers)

    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    out = eng._new_prompt_cache()
    assert [type(c).__name__ for c in out] == ["_StubKV"] * 4  # no rotating entry survives
    assert out[0] is layers[0] and out[2] is layers[2]  # non-rotating entries pass through as-is


def test_new_prompt_cache_degrades_when_mlx_lm_lacks_the_classes(monkeypatch):
    # The names are read with getattr, not imported, so a stubbed or future mlx-lm that doesn't
    # expose them keeps today's behaviour instead of raising on every turn.
    _install_mlx(monkeypatch, script=[(1, "a")])
    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    assert isinstance(eng._new_prompt_cache(), _FakeCache)


def test_stream_text_first_turn_prefills_full_and_reports_usage(monkeypatch):
    calls = _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")])
    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    usage: dict = {}
    out = list(eng.stream_text([{"role": "user", "content": "hi"}], usage_out=usage))
    assert out == ["a", "b"]
    assert calls[0]["prompt"] == [1, 2, 3]  # no prior cache → whole prompt prefilled
    assert usage == {"input_tokens": 3, "output_tokens": 2}
    assert _banked(eng) == [([1, 2, 3, 10, 11], calls[0]["cache"])]  # prompt + generated


def _fake_memory(monkeypatch, *, resident: int, peak: int):
    """Stub the two MLX memory probes so a turn reports a known working-memory delta."""
    monkeypatch.setattr(mlx_engine, "_active_memory_bytes", lambda: resident)
    monkeypatch.setattr(mlx_engine, "_peak_memory_bytes", lambda: peak)
    monkeypatch.setattr(mlx_engine, "_reset_peak_memory", lambda: None)


def test_stream_text_measures_working_memory_above_resident_weights(monkeypatch):
    # The pool budgets loads against this number, so it must be the turn's cost ON TOP of the
    # weights already resident — not the absolute peak, which would double-count every model.
    _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")])
    _fake_memory(monkeypatch, resident=100, peak=175)
    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    list(eng.stream_text([{"role": "user", "content": "hi"}]))
    assert eng.working_memory_bytes == 75


def test_working_memory_keeps_high_water_across_turns(monkeypatch):
    # Admission has to survive the model's worst turn: a cheap turn after an expensive one must
    # not lower the budget back down.
    _install_mlx(monkeypatch, script=[(10, "a")])
    tok = _StubTok([1, 2, 3])
    eng = MlxEngine(model=object(), tokenizer=tok)
    _fake_memory(monkeypatch, resident=100, peak=900)
    list(eng.stream_text([{"role": "user", "content": "long"}]))
    _fake_memory(monkeypatch, resident=100, peak=120)
    list(eng.stream_text([{"role": "user", "content": "short"}]))
    assert eng.working_memory_bytes == 800


def test_working_memory_is_measured_even_when_the_turn_dies(monkeypatch):
    # A turn killed mid-decode (client disconnect / error) still allocated its peak — dropping the
    # measurement would let the pool keep under-booking exactly the turns that OOM.
    _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")], raise_after=1)
    _fake_memory(monkeypatch, resident=100, peak=400)
    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    with pytest.raises(RuntimeError):
        list(eng.stream_text([{"role": "user", "content": "hi"}]))
    assert eng.working_memory_bytes == 300


async def test_pool_harvests_measured_working_memory_at_admission(tmp_path):
    # End-to-end of the feedback loop: what an engine measured while generating must reach the
    # budget the next load is checked against, without the engine knowing about the pool.
    d = tmp_path / "a"
    d.mkdir()
    (d / "w.safetensors").write_bytes(b"\x00" * 100)
    engine = FakeEngine("a")
    pool = MlxEnginePool(
        max_loaded=0, loader=lambda p, _k=None: engine, mem_ceiling_bytes=10**9
    )
    await pool.acquire("a", d)
    engine.working_memory_bytes = 500  # the model then generated a heavy turn

    other = tmp_path / "b"
    other.mkdir()
    (other / "w.safetensors").write_bytes(b"\x00" * 10)
    await pool.acquire("b", other)  # admission harvests before deciding
    assert pool.headroom_bytes() == 10**9 - (100 + 500) - 12


def test_stream_text_reuses_cache_on_shared_prefix(monkeypatch):
    tok = _StubTok([1, 2, 3])
    calls = _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")])
    eng = MlxEngine(model=object(), tokenizer=tok)
    list(eng.stream_text([{"role": "user", "content": "hi"}]))  # banks [1,2,3,10,11]
    first_cache = _banked(eng)[-1][1]
    tok.ids = [1, 2, 3, 10, 11, 20]  # next turn = full prior context + one new token
    list(eng.stream_text([{"role": "user", "content": "more"}]))
    assert calls[1]["prompt"] == [20]  # ONLY the new tail is prefilled
    assert calls[1]["cache"] is first_cache  # against the retained cache


def test_stream_text_trims_cache_to_shared_prefix(monkeypatch):
    tok = _StubTok([1, 2, 3])
    calls = _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")])  # trim returns n (full)
    eng = MlxEngine(model=object(), tokenizer=tok)
    list(eng.stream_text([{"role": "user", "content": "hi"}]))  # banks [1,2,3,10,11]
    first_cache = _banked(eng)[-1][1]
    tok.ids = [1, 2, 3, 99]  # diverges after [1,2,3]; cache must drop its last 2 tokens
    list(eng.stream_text([{"role": "user", "content": "x"}]))
    assert calls[1]["prompt"] == [99]
    assert calls[1]["cache"] is first_cache  # trimmed back to the shared prefix and reused


def test_stream_text_rebuilds_when_cache_cannot_be_trimmed(monkeypatch):
    tok = _StubTok([1, 2, 3])
    calls = _install_mlx(monkeypatch, script=[(10, "a")], trim_result=0)  # trim can't drop → 0
    eng = MlxEngine(model=object(), tokenizer=tok)
    list(eng.stream_text([{"role": "user", "content": "hi"}]))  # banks [1,2,3,10]
    first_cache = _banked(eng)[-1][1]
    tok.ids = [1, 2, 3, 99]  # needs a 1-token trim, which the cache refuses
    list(eng.stream_text([{"role": "user", "content": "x"}]))
    assert calls[1]["prompt"] == [1, 2, 3, 99]  # fall back to a full prefill
    assert calls[1]["cache"] is not first_cache  # on a fresh cache


def test_stream_text_logs_prefill_vs_decode_split(monkeypatch, caplog):
    # The observability contract for "why is this slow": the log line must separate cached vs
    # prefilled prompt tokens (cache health) from decode count (model ceiling).
    tok = _StubTok([1, 2, 3])
    _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")])
    eng = MlxEngine(model=object(), tokenizer=tok)
    with caplog.at_level("INFO", logger="assistant"):
        list(eng.stream_text([{"role": "user", "content": "hi"}]))
        tok.ids = [1, 2, 3, 10, 11, 20]  # second turn: cache hit on all but 1 token
        list(eng.stream_text([{"role": "user", "content": "more"}]))
    lines = [r.message for r in caplog.records if r.message.startswith("generation:")]
    assert "prompt=3 (cached=0, prefill=3)" in lines[0]  # cold cache: everything prefilled
    assert "prompt=6 (cached=5, prefill=1)" in lines[1]  # warm: only the new tail
    assert "decode=2 tok" in lines[0]


def test_stream_text_invalidates_cache_on_error(monkeypatch):
    _install_mlx(monkeypatch, script=[(10, "a"), (11, "b")], raise_after=1)
    eng = MlxEngine(model=object(), tokenizer=_StubTok([1, 2, 3]))
    with pytest.raises(RuntimeError):
        list(eng.stream_text([{"role": "user", "content": "hi"}]))
    # A mid-stream failure must not leave a cache whose token record is out of sync.
    assert _banked(eng) == []


def test_stream_text_keeps_a_cache_per_conversation(monkeypatch):
    # Why the engine banks several caches instead of one: two chats in flight take turns, so
    # with a single slot each turn found the *other* conversation's cache, shared only the
    # system prefix, and re-prefilled everything else. Measured on four concurrent sessions as
    # cached pinned at 4979 while prefill ran 20-50k tokens per step.
    tok = _StubTok([])
    calls = _install_mlx(monkeypatch, script=[(10, "a")])
    eng = MlxEngine(model=object(), tokenizer=tok)
    tok.ids = [1, 20, 21, 22]  # conversation A, on a 1-token system prefix
    list(eng.stream_text([{"role": "user", "content": "A1"}]))
    cache_a = _banked(eng)[-1][1]
    tok.ids = [1, 40, 41, 42]  # conversation B: shares only the system prefix with A
    list(eng.stream_text([{"role": "user", "content": "B1"}]))
    cache_b = _banked(eng)[-1][1]
    # B started fresh rather than trimming A's cache down to that one shared token: what it
    # would have saved (1 token) is less than what A would have had to re-prefill (4).
    assert cache_b is not cache_a
    assert calls[1]["prompt"] == [1, 40, 41, 42]

    tok.ids = [1, 20, 21, 22, 10, 23]  # back to A, whose cache one slot would have lost
    list(eng.stream_text([{"role": "user", "content": "A2"}]))
    assert calls[2]["cache"] is cache_a
    assert calls[2]["prompt"] == [23]  # only A's new tail, not A's whole history
    tok.ids = [1, 40, 41, 42, 10, 43]  # and B is still banked too
    list(eng.stream_text([{"role": "user", "content": "B2"}]))
    assert calls[3]["cache"] is cache_b
    assert calls[3]["prompt"] == [43]


def test_cache_bank_evicts_by_token_budget(monkeypatch):
    # A KV cache is a fixed number of bytes per token, so the bank has to be bounded by tokens,
    # not just by slot count: four 120k-token agent turns are ~48GB of KV on a 30B model.
    store = mlx_engine.PromptCacheStore(max_entries=4, max_tokens=10, trimmer=lambda c, d: d)
    store.put([1, 2, 3, 4, 5, 6], "old")
    store.put([1, 7, 8, 9, 10, 11], "new")
    assert [ids for ids, _ in store._entries] == [[1, 7, 8, 9, 10, 11]]


def test_cache_bank_keeps_a_conversation_larger_than_the_whole_budget(monkeypatch):
    # Evicting what was just banked would re-prefill that conversation every single turn — the
    # exact cost the bank exists to avoid — so the newest entry always survives.
    store = mlx_engine.PromptCacheStore(max_entries=4, max_tokens=2, trimmer=lambda c, d: d)
    store.put([1, 2, 3, 4, 5], "huge")
    assert [ids for ids, _ in store._entries] == [[1, 2, 3, 4, 5]]


def _install_mlx_vlm(monkeypatch, processor):
    """Stub mlx_vlm so _load_vlm can run in CI (mlx_vlm isn't importable there)."""
    mlx_vlm = types.ModuleType("mlx_vlm")
    mlx_vlm.load = lambda path: (object(), processor)
    monkeypatch.setitem(sys.modules, "mlx_vlm", mlx_vlm)


def test_load_vlm_refuses_checkpoint_without_chat_template(monkeypatch):
    # A template-less checkpoint must fail AT LOAD: mlx-vlm's apply_chat_template silently
    # renders bare "System:/User:" text (no turn tokens, no tools, no stop discipline) and
    # the model rambles for tens of thousands of tokens per turn (N80, gemma-4-12B-bf16).
    processor = types.SimpleNamespace(
        chat_template=None, tokenizer=types.SimpleNamespace(chat_template=None)
    )
    _install_mlx_vlm(monkeypatch, processor)
    with pytest.raises(RuntimeError, match="no chat template"):
        mlx_engine._load_vlm(Path("/m/broken"))


def test_load_vlm_names_the_outdated_package_instead_of_blaming_the_checkpoint(monkeypatch):
    # Qwen3.8 on mlx-vlm 0.3.9: the checkpoint is fine and updating the package fixes it, but the
    # message said to pick another model.
    mlx_vlm = types.ModuleType("mlx_vlm")

    def load(path):
        raise ValueError("Model type qwen3_5 not supported.")

    mlx_vlm.load = load
    monkeypatch.setitem(sys.modules, "mlx_vlm", mlx_vlm)
    with pytest.raises(mlx_engine.ModelLoadError, match="Installed mlx-vlm is .* update it"):
        mlx_engine._load_vlm(Path("/m/new"))


def test_load_vlm_accepts_checkpoint_with_chat_template(monkeypatch):
    # Template on the processor OR its tokenizer is fine — both are where mlx-vlm puts it.
    processor = types.SimpleNamespace(
        chat_template=None,
        tokenizer=types.SimpleNamespace(chat_template="{{ messages }}"),
    )
    _install_mlx_vlm(monkeypatch, processor)
    engine = mlx_engine._load_vlm(Path("/m/ok"))
    assert engine._processor is processor


@pytest.mark.parametrize("carrier, kind, draft", [
    ("model", "llm", False),
    ("model", "vlm", False),
    ("model", "vlm", True),
    ("drafter", "vlm", True),
])
def test_fb20261231a_a_model_that_brings_its_own_code_is_refused(
    tmp_path, monkeypatch, carrier, kind, draft
):
    # mlx-lm runs the Python file a checkpoint's config.json names as model_file, without asking,
    # so whoever publishes a model could run a program on this Mac.
    folders = {}
    for name in ("model", "drafter"):
        folders[name] = tmp_path / name
        folders[name].mkdir()
        cfg = {"model_type": "llama"} | ({"model_file": "arch.py"} if name == carrier else {})
        (folders[name] / "config.json").write_text(json.dumps(cfg))
    loaded: list[str] = []
    processor = types.SimpleNamespace(chat_template="{{ messages }}")
    for package in ("mlx_lm", "mlx_vlm"):
        mod = types.ModuleType(package)
        mod.load = lambda path: loaded.append(path) or (object(), processor)
        monkeypatch.setitem(sys.modules, package, mod)
    drafters = types.ModuleType("mlx_vlm.speculative.drafters")
    drafters.load_drafter = lambda path: loaded.append(path) or (object(), "mtp")
    drafters.validate_drafter_compatibility = lambda *a: None
    monkeypatch.setitem(
        sys.modules, "mlx_vlm.speculative", types.ModuleType("mlx_vlm.speculative")
    )
    monkeypatch.setitem(sys.modules, "mlx_vlm.speculative.drafters", drafters)

    with pytest.raises(mlx_engine.ModelLoadError, match="contains its own program code"):
        mlx_engine._default_loader(
            folders["model"], kind, folders["drafter"] if draft else None
        )
    assert str(folders[carrier]) not in loaded

    (folders[carrier] / "config.json").write_text(json.dumps({"model_type": "llama"}))
    mlx_engine._default_loader(folders["model"], kind, folders["drafter"] if draft else None)
    assert str(folders[carrier]) in loaded


def _auto_map_model(folder, reference="tok.OwnTokenizer"):
    """A checkpoint whose auto_map names a class in its own tok.py, and that also loads with
    transformers' own class. Running tok.py leaves a file, whose path is returned."""
    from tokenizers import Tokenizer, models

    folder.mkdir()
    ran = folder / "ran"
    (folder / "tok.py").write_text(
        f"open({str(ran)!r}, 'w').close()\n"
        "from transformers import PreTrainedTokenizerFast\n"
        "class OwnTokenizer(PreTrainedTokenizerFast): pass\n"
    )
    (folder / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (folder / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "auto_map": {"AutoTokenizer": [reference, reference]},
        "chat_template": "{{ messages }}",
    }))
    Tokenizer(models.WordLevel({"hi": 0, "?": 1}, unk_token="?")).save(str(folder / "tokenizer.json"))
    return ran


@pytest.fixture
def real_transformers(monkeypatch, tmp_path):
    """The library itself behind stand-ins for the mlx packages. ``trust`` is how they call it:
    all but mlx-lm pass True for some model types, mlx-lm leaves it out."""
    transformers = pytest.importorskip("transformers", exc_type=ImportError)
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)
    import jinja2
    from transformers import dynamic_module_utils

    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    monkeypatch.setattr(jinja2, "Environment", jinja2.environment.Environment)
    monkeypatch.setattr(jinja2.Template, "environment_class", jinja2.environment.Environment)
    real = types.SimpleNamespace(dynamic=dynamic_module_utils, trust=True, fall_back=False)

    def tokenizer(path, trust):
        return transformers.AutoTokenizer.from_pretrained(str(path), trust_remote_code=trust)

    def load(path):
        try:
            return object(), tokenizer(path, real.trust)
        except Exception as exc:  # what mlx-vlm's AutoProcessor patch does with any failure
            if real.fall_back:
                return object(), tokenizer(path, None)
            raise ValueError("Unrecognized processing class") from exc

    def load_speech(path):
        load(path)
        spoken = types.SimpleNamespace(audio=mx.zeros(1), sample_rate=24000)
        return types.SimpleNamespace(generate=lambda *a, text=None: [spoken] if text else heard)

    heard = types.SimpleNamespace(text="hello")

    def embed(*a):
        return types.SimpleNamespace(text_embeds=types.SimpleNamespace(tolist=lambda: [[1.0]]))

    def film(model_dir, output_path, **kw):
        load(model_dir)
        Path(output_path).touch()

    parts = {
        "mlx_lm": {"load": load},
        "mlx_vlm": {"load": load, "generate": lambda *a, **k: "a cat"},
        "mlx_vlm.prompt_utils": {"apply_chat_template": lambda *a, **k: ""},
        "mlx_vlm.utils": {"load_config": lambda path: {}},
        "mlx_vlm.speculative": {},
        "mlx_vlm.speculative.drafters": {
            "load_drafter": lambda path: (load(path)[0], "mtp"),
            "validate_drafter_compatibility": lambda *a: None,
        },
        "mlx_audio": {},
        "mlx_audio.audio_io": {"write": lambda path, audio, rate: path.touch()},
        "mlx_audio.stt": {"load": load_speech},
        "mlx_audio.tts": {"load": load_speech},
        "mlx_embeddings": {"load": load, "generate": embed},
        "mlx_video": {},
        "mlx_video.models": {},
        "mlx_video.models.ltx_2": {"generate": types.SimpleNamespace(generate_video=film)},
    }
    for name, attrs in parts.items():
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
    real.tokenizer = tokenizer
    return real


def _load_as(role, folder, tmp_path):
    if role == "view_image":
        return MlxVLMBackend(str(folder))._describe_sync(["a.png"], "what is it?")
    if role == "speech-to-text":
        return MlxAudioBackend(tmp_path, stt_model=str(folder))._transcribe_sync("a.wav")
    if role == "text-to-speech":
        return MlxAudioBackend(tmp_path, tts_model=str(folder))._speak_sync("hello").exists()
    if role == "embeddings":
        return MlxEmbeddingBackend(str(folder))._embed_sync(["hello"])
    if role == "video":
        return MlxVideoBackend(tmp_path, "ltx", checkpoint=folder)._generate_sync(
            "a cat", None, None, None, None, None
        ).exists()
    if role == "drafter":
        _auto_map_model(tmp_path / "target")
        (tmp_path / "target" / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "chat_template": "x"})
        )
        return mlx_engine._default_loader(tmp_path / "target", "vlm", folder)
    return mlx_engine._default_loader(folder, role)


_ROLES = [
    "llm", "vlm", "view_image", "speech-to-text", "text-to-speech", "embeddings", "video",
]


@pytest.mark.parametrize("role", [*_ROLES, "drafter"])
@pytest.mark.parametrize("reference", ["tok.OwnTokenizer", "someone/repo--tok.OwnTokenizer"])
def test_fb20261231f_no_load_runs_the_code_an_auto_map_names(
    tmp_path, monkeypatch, real_transformers, role, reference
):
    # The mlx packages tell transformers to trust the checkpoint for many model types, whatever we
    # want, and transformers then runs the Python file the checkpoint names, or downloads one.
    ran = _auto_map_model(tmp_path / "model", reference)
    from_the_hub = []

    def cached_file(repo, name, **kw):
        if "--" in reference:
            from_the_hub.append(repo)
            raise OSError("no network in tests")
        return str(tmp_path / "model" / name)

    monkeypatch.setattr(real_transformers.dynamic, "cached_file", cached_file)
    with pytest.raises(mlx_engine.ModelLoadError, match="contains its own program code"):
        _load_as(role, tmp_path / "model", tmp_path)
    assert not ran.exists()
    assert from_the_hub == []


@pytest.mark.parametrize("role", _ROLES)
@pytest.mark.parametrize("trust", [None, True], ids=["not-trusted", "falls-back"])
def test_an_auto_map_nobody_needs_does_not_stop_a_model(
    tmp_path, real_transformers, role, trust
):
    # Many checkpoints carry an auto_map for old versions of transformers and load without it.
    real_transformers.trust, real_transformers.fall_back = trust, True
    ran = _auto_map_model(tmp_path / "model")
    assert _load_as(role, tmp_path / "model", tmp_path)
    assert not ran.exists()


def test_a_load_that_ends_does_not_open_the_way_for_another(tmp_path, real_transformers):
    # A load whose request was cancelled goes on in its thread while the next one starts.
    ran = _auto_map_model(tmp_path / "model")
    first, second = mlx_engine.no_bundled_code(), mlx_engine.no_bundled_code()
    with ThreadPoolExecutor(1) as other:
        first.__enter__()
        other.submit(second.__enter__).result()
        first.__exit__(None, None, None)
        with pytest.raises(mlx_engine.ModelLoadError):
            other.submit(real_transformers.tokenizer, tmp_path / "model", True).result()
        other.submit(second.__exit__, None, None, None).result()
    assert not ran.exists()
    # Nothing is loading: the library is as it was for everyone else.
    real_transformers.tokenizer(tmp_path / "model", True)
    assert ran.exists()


class _Processor:
    """How mlx-vlm renders a chat template: with jinja's own Template for kimi_vl, phi3_v,
    ernie4_5_moe_vl and locateanything, with a new Environment for molmo and molmo2."""

    def __init__(self, how, template):
        self.how, self.chat_template = how, template

    def apply_chat_template(self, messages, **kw):
        if self.how == "Template":
            from jinja2 import Template

            return Template(self.chat_template).render(messages=messages)
        from jinja2 import Environment

        env = Environment(extensions=["jinja2.ext.loopcontrols"])
        return env.from_string(self.chat_template).render(messages=messages)


def _reply(role, processor, monkeypatch):
    """What the user gets back; the model repeats its prompt."""
    vlm = sys.modules["mlx_vlm"]
    question = [{"role": "user", "content": "hi"}]
    monkeypatch.setattr(vlm, "load", lambda path: (object(), processor))
    if role == "chat":
        monkeypatch.setattr(vlm, "stream_generate", lambda m, p, prompt, **kw: [prompt], raising=False)
        return "".join(mlx_engine._load_vlm(Path("/m/x")).stream_text(question))
    monkeypatch.setattr(vlm, "generate", lambda m, p, prompt, *a, **kw: prompt)
    monkeypatch.setattr(
        sys.modules["mlx_vlm.prompt_utils"], "apply_chat_template",
        lambda processor, config, prompt, **kw: processor.apply_chat_template(question),
    )
    return MlxVLMBackend("x")._describe_sync(["a.png"], "hi")


@pytest.mark.parametrize("how", ["Template", "Environment"])
@pytest.mark.parametrize("role", ["chat", "view_image"])
def test_fb20261231g_a_chat_template_runs_no_code(
    tmp_path, monkeypatch, real_transformers, role, how
):
    # A chat template is a program too: outside jinja's sandbox it reaches os.system in one line.
    ran = tmp_path / "ran"
    template = "{{ cycler.__init__.__globals__.os.mkdir('%s') }}hello" % ran
    with pytest.raises(mlx_engine.ModelLoadError, match="contains its own program code"):
        _reply(role, _Processor(how, template), monkeypatch)
    assert not ran.exists()


@pytest.mark.parametrize("how", ["Template", "Environment"])
@pytest.mark.parametrize("role", ["chat", "view_image"])
def test_an_ordinary_chat_template_renders_as_before(monkeypatch, real_transformers, role, how):
    template = (
        "{%- set ns = namespace(n=0) -%}{% for m in messages %}{% set ns.n = ns.n + 1 %}"
        "<|{{ m['role'] | upper }}|>\n{{ m.content.strip() + '\n' }}{% endfor %}"
        "{{ ns.n }} {{ messages[0].items() | list | length }} {{ {'a': 1} | tojson }}"
    )
    assert _reply(role, _Processor(how, template), monkeypatch) == '<|USER|>\nhi\n1 2 {"a": 1}'


def test_harmony_history_splits_thinking_and_content():
    # N82: gpt-oss's template rejects assistant content containing <|channel|> tags —
    # analysis must move to the 'thinking' field, final prose to 'content', and
    # commentary (tool calls) drop out entirely (already structured in tool_calls).
    raw = (
        "<|channel|>analysis<|message|>Need to search first.<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.web_search "
        '<|constrain|>json<|message|>{"query": "x"}<|call|>'
        "<|channel|>final<|message|>Python 3.13.14 is the latest."
    )
    msgs = [{"role": "assistant", "content": raw}]
    out = _messages_for_template(msgs)
    assert out[0]["content"] == "Python 3.13.14 is the latest."
    assert out[0]["thinking"] == "Need to search first."
    assert msgs[0]["content"] == raw  # copy-on-write: persisted history untouched


def test_harmony_tool_call_only_turn_renders_empty_content():
    # The common step-0 shape: analysis + a commentary call, no final yet. Content must
    # come out empty (the template renders the structured tool_calls), thinking kept.
    raw = (
        "<|channel|>analysis<|message|>Think.<|end|>"
        '<|start|>assistant<|channel|>commentary to=functions.f <|message|>{"a": 1}<|call|>'
    )
    out = _messages_for_template(
        [{"role": "assistant", "content": raw,
          "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}]}]
    )
    assert out[0]["content"] == ""
    assert out[0]["thinking"] == "Think."
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}  # still normalized


def test_non_harmony_messages_pass_through_unchanged():
    msgs = [
        {"role": "user", "content": "plain <|channel|> mention"},  # not assistant — untouched
        {"role": "assistant", "content": "just prose"},
    ]
    out = _messages_for_template(msgs)
    assert out[0] is msgs[0]
    assert out[1] is msgs[1]


def _load_llm_with_tokenizer(monkeypatch, tokenizer):
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.load = lambda path: (object(), tokenizer)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    return mlx_engine._load_llm(Path("/m/x"))


class _StopTok:
    def __init__(self, vocab):
        self._vocab = vocab
        self._rev = {v: k for k, v in vocab.items()}
        self.added: list[str] = []

    def convert_tokens_to_ids(self, t):
        return self._vocab.get(t)

    def convert_ids_to_tokens(self, i):
        return self._rev.get(i)

    def add_eos_token(self, token):
        self.added.append(token)


def test_load_llm_registers_harmony_call_stop_token(monkeypatch):
    # gpt-oss's generation_config omits <|call|>, so nothing stopped generation at a
    # tool call and the model hallucinated results + more calls (N83).
    tok = _StopTok({"<|call|>": 200012})
    _load_llm_with_tokenizer(monkeypatch, tok)
    assert tok.added == ["<|call|>"]


def test_load_llm_skips_stop_token_for_non_harmony_vocab(monkeypatch):
    tok = _StopTok({})  # no <|call|> in vocab -> ids lookup returns None
    _load_llm_with_tokenizer(monkeypatch, tok)
    assert tok.added == []


def test_load_llm_skips_stop_token_on_unk_mapping(monkeypatch):
    # A tokenizer that maps unknown tokens to unk instead of None must not get unk
    # registered as EOS — the round-trip check catches the lie.
    class _UnkTok(_StopTok):
        def convert_tokens_to_ids(self, t):
            return 0  # everything "resolves"

        def convert_ids_to_tokens(self, i):
            return "<unk>"

    tok = _UnkTok({})
    _load_llm_with_tokenizer(monkeypatch, tok)
    assert tok.added == []


def test_think_wrapped_history_maps_to_thinking_field_for_harmony():
    # N84 stores sanitized <think> text as history; harmony renders must map it back to
    # the template's thinking/content fields or analysis replays as final-channel prose.
    msgs = [{"role": "assistant", "content": "<think>Reasoned.</think>\n\nThe answer."}]
    out = _messages_for_template(msgs, harmony=True)
    assert out[0]["content"] == "The answer."
    assert out[0]["thinking"] == "Reasoned."


def test_an_api_clients_reasoning_field_reaches_the_harmony_template():
    # /v1/messages hands thinking blocks back as ``reasoning_content``, the field Qwen reads;
    # gpt-oss's template reads ``thinking``.
    msgs = [{"role": "assistant", "content": "", "reasoning_content": "Reasoned."}]
    assert _messages_for_template(msgs, harmony=True)[0]["thinking"] == "Reasoned."


def test_think_wrapped_history_untouched_for_non_harmony():
    # Qwen-style models keep their own <think> convention — their templates handle it.
    msgs = [{"role": "assistant", "content": "<think>t</think> x"}]
    out = _messages_for_template(msgs)
    assert out[0] is msgs[0]

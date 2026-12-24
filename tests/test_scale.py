"""Shipped behaviour that broke, froze or grew without bound once the input got large.

Ids are rows of docs/regressions.md. The time limits are far above the fixed cost (all of these
take milliseconds) and far below the unfixed one, so a slow CI machine does not trip them."""

import asyncio
import json
import os
import random
import re
import time

import pytest

from assistant.agent.diff import Unread, build_turn_changes, read_snapshot
from assistant.agent.loop import AgentLoop, _referenced_paths
from assistant.agent.session import SessionStore
from assistant.agent.trace import TraceStore, TurnTrace
from assistant.memory.file_provider import FileMemoryProvider
from assistant.models import tool_parsing as tp
from assistant.tools import shell
from assistant.tools.base import ToolContext, ToolResult
from assistant.tools import build_registry


@pytest.fixture(autouse=True)
def _path_cache(monkeypatch):
    monkeypatch.setattr(shell, "_user_path_cache", os.environ["PATH"])


@pytest.mark.parametrize(
    "text",
    [
        "to=functions.a <|message|>{x " * 400,
        "<tool_call>x" * 20_000,
        "<function=a>x" * 20_000,
        "<function=a" * 20_000,
        "<function=a>" + "<parameter=k>x" * 20_000 + "</function>",
        "<tool_call>" + '{"a": ' * 900 + '"x" ' + "y" * 200_000,
        "<tool_call>" + "[" * 100_000,
    ],
    ids=["harmony", "hermes", "function", "no-bracket", "parameter", "nested-json", "deep"],
)
def test_fb20261224a_repeated_tool_markup_does_not_freeze_the_backend(text):
    # The parser runs on the event loop: while it backtracks, no other chat, no /status and no
    # Telegram message is answered, and the app restarts the backend after three missed probes.
    t0 = time.perf_counter()
    tp.parse_tool_calls(text)
    assert time.perf_counter() - t0 < 1.0


def test_linear_scanners_agree_with_the_lazy_regexes():
    pieces = [
        "<tool_call>", "</tool_call>", "<function=", "<function=a>", "<function= >", "<function>",
        "</function>", "<parameter=k>", "<parameter=k >", "</parameter>", "to=functions.", "a.b",
        "<|message|>", "<|call|>", "{", "}", '{"x": 1}', " ", "\n", ">", "t",
    ]
    rnd = random.Random(7)
    dot = re.DOTALL
    for _ in range(20_000):
        s = "".join(rnd.choice(pieces) for _ in range(rnd.randrange(14)))
        assert tp._blocks(s, "<tool_call>", "</tool_call>") == re.findall(
            r"<tool_call>\s*(.*?)\s*</tool_call>", s, dot
        )
        for tag, name in ((tp._FUNCTION_TAG, "function"), (tp._PARAM_TAG, "parameter")):
            assert tp._named_blocks(s, tag) == re.findall(
                rf"<{name}=([^>\s]+)\s*>(.*?)</{name}>", s, dot
            )
        assert tp._harmony_calls(s) == re.findall(
            r"to=functions\.([\w.-]+).*?<\|message\|>\s*(\{.*?\})\s*(?:<\|call\|>|$)", s, dot
        )


def test_json_values_are_found_inside_a_value_that_never_closes():
    rnd = random.Random(11)
    pieces = ["{", "}", "[", "]", '"a": ', '"b"', ",", "1", ' {"n": [1]} ', '"{"', '"\\"[', " x "]

    def every_opener(s):
        out, i, decoder = [], 0, json.JSONDecoder()
        while i < len(s):
            if s[i] in "{[":
                try:
                    value, i = decoder.raw_decode(s, i)
                    out.append(value)
                    continue
                except json.JSONDecodeError:
                    pass
            i += 1
        return out

    for _ in range(20_000):
        s = "".join(rnd.choice(pieces) for _ in range(rnd.randrange(16)))
        assert tp._iter_json_values(s) == every_opener(s), s


async def test_fb20261224b_memory_with_a_unicode_line_break_survives(tmp_path):
    # Text pasted from a web page carries U+2028. The memory was accepted, never found again, and
    # the next edit of any other memory deleted it from the file for good.
    text = "first\u2028second\u0085third"
    memory = FileMemoryProvider(tmp_path)
    kept = await memory.write(text)
    other = await memory.write("other")
    assert [m["content"] for m in await FileMemoryProvider(tmp_path).all()] == ["other", text]
    assert await memory.delete(other["id"])
    assert await FileMemoryProvider(tmp_path).all() == [kept]


async def test_memory_sees_edits_made_to_the_file_by_hand(tmp_path):
    memory = FileMemoryProvider(tmp_path)
    await memory.write("old fact")
    assert await memory.search("old")
    path = tmp_path / "memories.jsonl"
    path.write_text(path.read_text().replace("old fact", "new fact!"))
    assert await memory.search("old") == []
    assert (await memory.search("new"))[0]["content"] == "new fact!"


async def test_memory_edits_touch_only_their_own_line(tmp_path):
    memory = FileMemoryProvider(tmp_path)
    path = tmp_path / "memories.jsonl"
    path.write_text("not json\n\n")
    ids = [(await memory.write(f"m{i}"))["id"] for i in range(6)]
    await memory.delete(ids[1])
    await memory.update(ids[4], "changed", ["t"])
    await memory.delete(ids[0])
    ids.append((await memory.write("m6"))["id"])
    await memory.update(ids[2], "changed too")
    want = ["m6", "m5", "changed", "m3", "changed too"]
    assert [m["content"] for m in await memory.all()] == want
    assert [m["content"] for m in await FileMemoryProvider(tmp_path).all()] == want
    assert path.read_text().startswith("not json\n")


async def test_memory_overlapping_edits_all_land(tmp_path):
    class Slow:
        def available(self):
            return True

        async def embed(self, texts):
            await asyncio.sleep(0.01)
            return [[1.0, 0.0] for _ in texts]

    memory = FileMemoryProvider(tmp_path, Slow())
    ids = [(await memory.write(f"m{i}"))["id"] for i in range(8)]
    fresh = FileMemoryProvider(tmp_path, Slow())
    await asyncio.gather(
        *(fresh.update(i, f"new {i}") for i in ids[4:]), *(fresh.delete(i) for i in ids[:4])
    )
    want = [f"new {i}" for i in reversed(ids[4:])]
    assert [m["content"] for m in await FileMemoryProvider(tmp_path).all()] == want


async def _run_tool(handler, tmp_path):
    tool = type("T", (), {"name": "t", "handler": staticmethod(handler)})()
    ctx = ToolContext(cwd=tmp_path)
    loop = AgentLoop(None, build_registry(), None, ctx)
    return [e async for e in loop._run_tool_with_progress(tool, {"arguments": {}}, ctx)]


async def test_fb20261224c_a_quick_tool_does_not_wait_out_the_poll_interval(tmp_path):
    # Every tool call cost at least 0.25 s, so a turn that reads forty files idled for ten seconds.
    async def handler(args, ctx):
        ctx.on_progress(0.5, "half")
        await asyncio.sleep(0.001)
        return ToolResult(True, "ok")

    t0 = time.perf_counter()
    for _ in range(8):
        events = await _run_tool(handler, tmp_path)
        assert [e["type"] for e in events] == ["progress", "result"]
    assert time.perf_counter() - t0 < 1.0


async def test_fb20261224d_bash_output_is_not_held_in_memory(tmp_path, monkeypatch):
    # `yes` for the two-minute default timeout is tens of gigabytes: it took the whole machine
    # down with it, next to a model that already fills most of the memory.
    monkeypatch.setattr(shell, "_CAPTURE_END", 100_000)
    seen = []
    monkeypatch.setattr(
        shell, "_bound_output", lambda *a: seen.append(a) or "x"
    )
    proc_input = "head -c 5000000 /dev/zero | tr '\\0' 'a'; printf THE-END"
    bash = build_registry().get("bash")
    assert (await bash.handler({"command": proc_input}, ToolContext(cwd=tmp_path))).ok
    head, dropped, tail, _spill = seen[0]
    assert len(head) == 100_000 and len(tail) <= 200_000 and tail.endswith(b"THE-END")
    assert len(head) + dropped + len(tail) == 5_000_007


async def test_bash_keeps_both_ends_and_says_what_it_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(shell, "_CAPTURE_END", 100_000)
    ctx = ToolContext(cwd=tmp_path, output_spill_dir=tmp_path / "spill")
    command = "printf START; head -c 5000000 /dev/zero | tr '\\0' 'a'; printf THE-END"
    res = await build_registry().get("bash").handler({"command": command}, ctx)
    assert res.content.startswith("[exit 0]\nSTART") and res.content.endswith("THE-END")
    (spilled,) = (tmp_path / "spill").iterdir()
    assert "bytes dropped" in spilled.read_text()


async def test_stopping_a_turn_kills_the_command_it_was_running(tmp_path):
    bash = build_registry().get("bash")
    command = "while :; do date > beat; sleep 0.05; done"
    task = asyncio.create_task(bash.handler({"command": command}, ToolContext(cwd=tmp_path)))
    beat = tmp_path / "beat"
    for _ in range(100):
        await asyncio.sleep(0.05)
        if beat.exists():
            break
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.2)
    beat.unlink()
    await asyncio.sleep(0.4)
    assert not beat.exists()


def test_long_dashes_in_a_message_are_scanned_once(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    t0 = time.perf_counter()
    found = _referenced_paths("-" * 200_000 + " a.txt ~a.txt", tmp_path)
    assert time.perf_counter() - t0 < 1.0
    assert found == [str(tmp_path / "a.txt")]


async def test_grep_and_glob_leave_the_event_loop_free(tmp_path):
    for i in range(1500):
        (tmp_path / f"f{i}.txt").write_text("line\n" * 200)
    (tmp_path / "bin").write_bytes(b"\x00\xff" * 100)
    (tmp_path / "latin").write_bytes(b"needle \xe9")
    (tmp_path / "hit").write_text("one\ntwo needle\n")
    tools, ctx = build_registry(), ToolContext(cwd=tmp_path)
    worst = 0.0

    async def watch():
        nonlocal worst
        while True:
            t0 = time.perf_counter()
            await asyncio.sleep(0.001)
            worst = max(worst, time.perf_counter() - t0)

    watcher = asyncio.create_task(watch())
    t0 = time.perf_counter()
    res = await tools.get("grep").handler({"pattern": "needle"}, ctx)
    took = time.perf_counter() - t0
    watcher.cancel()
    assert res.content == f"{tmp_path / 'hit'}:2: two needle"
    assert worst < max(took / 2, 0.05)


def test_session_list_and_search_follow_the_files(tmp_path):
    def save(sid, *texts, title=None):
        s = SessionStore(tmp_path).get_or_create(sid, model="m")
        s.messages = [{"role": "user", "content": t} for t in texts]
        s.title = title
        SessionStore(tmp_path).checkpoint(s)

    save("a", 'say "hi"\nthere')
    save("b", "Ünïcode 台北 back\\slash", title="Trip")
    save("c")
    store = SessionStore(tmp_path)

    def search(q):
        return sorted(h["id"] for h in store.search_sessions(q))

    assert {s["id"] for s in store.list_sessions()} == {"a", "b", "c"}
    assert search('"hi"\nth') == ["a"] and search("hi\" there") == ["a"]
    assert search("ÜNÏCODE") == ["b"] and search("back\\sl") == ["b"] and search("trip") == ["b"]
    assert search("new chat") == ["c"]  # a title that is written nowhere in the file
    assert search("system_prompt") == []
    save("a", "changed text")
    (tmp_path / "c.json").unlink()
    assert {s["title"] for s in store.list_sessions()} == {"changed text", "Trip"}
    assert search("changed") == ["a"] and search('"hi"') == []


def test_traces_on_disk_are_not_kept_in_memory(tmp_path):
    store = TraceStore(tmp_path)
    for i in range(3):
        trace = TurnTrace.new("s", "m", f"q{i}")
        trace.created_at = float(i)
        store.record(trace)
    assert not store._cache
    assert [t["user_text"] for t in store.list_for_session("s")] == ["q2", "q1", "q0"]
    assert store.get(trace.turn_id)["user_text"] == "q2"
    assert store.clear() == 3 and store.list_for_session("s") == []


def test_a_big_binary_is_compared_without_reading_it(tmp_path):
    big = tmp_path / "dump.bin"
    big.write_bytes(b"\x00" * 1_500_000)
    before = read_snapshot(big)
    assert isinstance(before, Unread)
    assert build_turn_changes({"dump.bin": (before, read_snapshot(big))}).files == []
    big.write_bytes(b"\x00" * 1_500_001)
    changes = build_turn_changes({"dump.bin": (before, read_snapshot(big))})
    assert changes.files[0].status == "modified"
    assert changes.diff == "# dump.bin (modified, binary — not shown)"
    assert read_snapshot(tmp_path / "missing") is None


def test_opened_conversations_do_not_pile_up_in_memory(tmp_path):
    SessionStore(tmp_path).create()
    seed = SessionStore(tmp_path)
    for i in range(100):
        s = seed.get_or_create(f"s{i}", model="m")
        s.add_user(f"q{i}")
        seed.checkpoint(s)
    store = SessionStore(tmp_path)
    held = store.get("s0")
    stopped = store.get_or_create("s1")
    stopped.add_user("stopped before the turn was saved")
    del stopped
    for i in range(2, 100):
        assert store.get(f"s{i}").messages[0]["content"] == f"q{i}"
    assert len(store._loaded()) <= 34
    assert store.get("s0") is held  # a turn in flight and a second request share one copy
    assert store.get("s1").messages[-1]["content"] == "stopped before the turn was saved"
    assert len(store.list_sessions()) == 101

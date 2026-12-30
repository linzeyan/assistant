"""Conversation compaction (spring1 S6). The tests pin the WHY: never split a tool exchange,
never drop history on an empty summary, prefer the model's real window over the fallback, and
keep the originals recoverable.
"""

import pytest

from assistant.agent.compaction import CompactionManager
from assistant.agent.loop import AgentLoop
from assistant.agent.session import Session
from assistant.agent.tokens import estimate_messages_tokens
from assistant.models.mlx_service import _extract_ctx, _read_context_window
from assistant.tools.approval import PolicyApprover
from assistant.tools.base import Tool, ToolContext, ToolResult
from assistant.tools.registry import ToolRegistry


class FakeLLM:
    def __init__(self, *, window=None, summary="SUMMARY TEXT"):
        self._window = window
        self._summary = summary
        self.summarize_calls: list = []

    async def context_window(self, model):
        return self._window

    def stream_chat(self, messages, model, tools=None, **params):
        self.summarize_calls.append(messages)
        summary = self._summary

        async def gen():
            if summary:
                yield {"type": "text", "content": summary}

        return gen()


def _mgr(llm, *, window_fallback=200, reserve=10, keep_recent=40):
    return CompactionManager(
        llm,
        context_window_fallback=window_fallback,
        reserve_tokens=reserve,
        keep_recent_tokens=keep_recent,
    )


def _over_budget_session():
    s = Session(id="c", model="m")
    s.messages = [{"role": "system", "content": "SYS"}]
    for k in range(8):
        s.messages.append({"role": "user", "content": f"U{k} " + "x" * 56})
        s.messages.append({"role": "assistant", "content": f"A{k} " + "y" * 56})
    return s


async def test_no_compaction_under_budget():
    s = Session(id="s", model="m")
    s.messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
    before = list(s.messages)
    assert await _mgr(FakeLLM(window=100_000)).maybe_compact(s, "m") is None
    assert s.messages == before  # untouched


async def test_compacts_over_budget_and_archives_originals():
    s = _over_budget_session()
    before = estimate_messages_tokens(s.messages)
    event = await _mgr(FakeLLM()).maybe_compact(s, "m")
    assert event is not None and event["type"] == "compaction"
    # Rebuilt as [system, summary, ...recent]; system preserved, recent starts on a turn.
    assert s.messages[0] == {"role": "system", "content": "SYS"}
    assert s.messages[1]["role"] == "user" and "SUMMARY TEXT" in s.messages[1]["content"]
    assert "conversation-summary" in s.messages[1]["content"]
    assert s.messages[2]["role"] == "user"  # recent begins on a user turn
    # Recent turns are kept verbatim (the very last original message survives).
    assert s.messages[-1] == {"role": "assistant", "content": "A7 " + "y" * 56}
    # Token footprint actually shrank, and it was reported.
    after = estimate_messages_tokens(s.messages)
    assert after < before == event["tokens_before"] and event["tokens_after"] == after
    # Originals are archived — nothing is lost.
    assert len(s.compactions) == 1
    rec = s.compactions[0]
    assert rec["dropped_count"] == rec["dropped"].__len__() > 0
    assert rec["dropped"][0] == {"role": "user", "content": "U0 " + "x" * 56}


async def test_split_turn_safety_keeps_tool_exchange_together():
    s = Session(id="t", model="m")
    s.messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "u0 " + "x" * 56},
        {"role": "assistant", "content": "a0 " + "y" * 56},
        {"role": "user", "content": "u1 " + "x" * 56},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "1", "type": "function",
                 "function": {"name": "read_file", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "1", "content": "t1 " + "z" * 56},
        {"role": "assistant", "content": "a1 final " + "y" * 52},
    ]
    # force_compact exercises the split logic directly (this small session is under budget).
    event = await _mgr(FakeLLM(), keep_recent=45).force_compact(s, "m")
    assert event is not None
    recent = s.messages[2:]  # after system + summary
    assert recent[0]["role"] == "user"  # boundary aligned to a turn start
    # The assistant(tool_calls) and its tool result are never separated.
    tool_idx = next(i for i, m in enumerate(recent) if m["role"] == "tool")
    assert recent[tool_idx - 1].get("tool_calls"), "tool result orphaned from its call"
    # The whole first turn (u0 + a0) was the only thing old enough to summarize.
    assert [m["content"] for m in s.compactions[0]["dropped"]] == [
        "u0 " + "x" * 56, "a0 " + "y" * 56
    ]


async def test_empty_summary_aborts_without_data_loss():
    s = _over_budget_session()
    before = list(s.messages)
    assert await _mgr(FakeLLM(summary="")).maybe_compact(s, "m") is None
    assert s.messages == before  # nothing dropped on a failed/empty summary
    assert s.compactions == []


async def test_detected_window_takes_precedence_over_fallback():
    s = _over_budget_session()  # ~300 tokens
    # Detected window is huge → under budget → no compaction, even with a tiny fallback.
    assert await _mgr(FakeLLM(window=100_000), window_fallback=50).maybe_compact(s, "m") is None
    # Window unknown → fall back to the (small) configured window → compaction triggers.
    assert await _mgr(FakeLLM(window=None), window_fallback=200).maybe_compact(s, "m")


async def test_force_compact_ignores_threshold_but_needs_old_turns():
    big = FakeLLM(window=100_000)
    # Single short turn: nothing old enough to summarize safely → None even when forced.
    short = Session(id="x", model="m")
    short.messages = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "hi"}]
    assert await _mgr(big).force_compact(short, "m") is None
    # A long session compacts under force despite being under the (huge) window budget.
    s = _over_budget_session()
    assert await _mgr(big).force_compact(s, "m") is not None


async def test_no_model_is_a_noop():
    s = _over_budget_session()
    assert await _mgr(FakeLLM()).maybe_compact(s, None) is None
    assert await _mgr(FakeLLM()).force_compact(s, None) is None


class WorkingLLM(FakeLLM):
    """Reads `steps` pages one call at a time, then answers; also writes the summaries."""

    def __init__(self, steps, *, pages=None, **kw):
        super().__init__(**kw)
        self._pages = pages or list(range(steps))
        self.sent: list[list[dict]] = []

    def stream_chat(self, messages, model, tools=None, **params):
        if tools is None:
            return super().stream_chat(messages, model)
        self.sent.append(messages)
        n = len(self.sent) - 1

        async def gen():
            if n < len(self._pages):
                call = {"id": f"c{n}", "name": "read_page", "arguments": {"page": self._pages[n]}}
                yield {"type": "assistant_content", "blocks": [
                    {"type": "thinking", "thinking": "", "signature": f"s{n}"},
                    {"type": "tool_use", "id": call["id"], "name": call["name"],
                     "input": call["arguments"]}]}
                yield {"type": "tool_calls", "tool_calls": [call]}
            else:
                yield {"type": "text", "content": "all read"}

        return gen()


async def _read_pages(llm, tmp_path, *, history=(), task="read every page"):
    """One turn that reads ~100-token pages."""
    ran = []

    async def read_page(args, ctx):
        ran.append(args["page"])
        return ToolResult(True, f"page {args['page']} " + "z" * 392)

    reg = ToolRegistry()
    reg.register(Tool("read_page", "", {"type": "object", "properties": {}}, read_page))
    loop = AgentLoop(
        llm, reg, PolicyApprover(approval_required=False), ToolContext(cwd=tmp_path),
        max_iters=60, compaction=_mgr(llm, reserve=300, keep_recent=40),
    )
    s = Session(id="long", model="m")
    s.messages = list(history)
    events = [e async for e in loop.run(s, task, "m")]
    return s, events, ran


async def test_a_long_turn_is_compacted_before_it_outgrows_the_window(tmp_path):
    # A turn of 100 large tool results sent 620,000 tokens to a model capped at 200,000: history
    # was only compacted between turns, and one turn can be the whole session.
    llm = WorkingLLM(30, window=5000)
    s, events, ran = await _read_pages(llm, tmp_path)
    assert events[-1]["type"] == "done"
    assert ran == list(range(30)), "every page is read once, in order"
    assert [e["type"] for e in events].count("compaction") >= 1
    assert max(estimate_messages_tokens(m) for m in llm.sent) <= 5000
    archived = [m["content"] for c in s.compactions for m in c["dropped"] if m["role"] == "tool"]
    kept = [m["content"] for m in s.messages if m["role"] == "tool"]
    assert [c.split()[1] for c in archived + kept] == [str(i) for i in range(30)]


async def test_the_request_and_the_latest_steps_survive_a_compaction_inside_the_turn(tmp_path):
    history = [{"role": "user", "content": "earlier"}, {"role": "assistant", "content": "reply"}]
    llm = WorkingLLM(30, window=5000)
    s, _, _ = await _read_pages(llm, tmp_path, history=history, task="read every page, then stop")
    system, summary, request, *steps = s.messages
    assert system["role"] == "system"
    assert "the first steps of the request below" in summary["content"]
    # The request stays the latest user message, so the date and memory blocks still ride it.
    assert request == {"role": "user", "content": "read every page, then stop"}
    assert [m["role"] for m in steps[:-1]] == ["assistant", "tool"] * (len(steps) // 2)
    for call, result in zip(steps[:-1:2], steps[1:-1:2], strict=True):
        assert call["tool_calls"][0]["id"] == result["tool_call_id"]
    # The summary is written from the request too, and from what each call was asked to do.
    transcript = llm.summarize_calls[0][1]["content"]
    assert "read every page, then stop" in transcript and '{"page": 3}' in transcript
    assert "earlier" in transcript


async def test_a_new_request_keeps_the_latest_steps_of_the_turn_before_it(tmp_path):
    llm = WorkingLLM(24, window=5000)
    s, _, _ = await _read_pages(llm, tmp_path)
    assert s.compactions == []
    after = WorkingLLM(3, window=5000)
    s, events, _ = await _read_pages(after, tmp_path, history=s.messages, task="and three more")
    assert [e["type"] for e in events].count("compaction") == 1
    summary, *kept = s.messages[1:]
    assert "Earlier turns were compacted" in summary["content"]
    assert kept[0]["role"] == "assistant" and kept[1]["tool_call_id"] == kept[0]["tool_calls"][0]["id"]
    assert {"role": "assistant", "content": "all read"} in kept
    assert estimate_messages_tokens(s.messages[2:]) >= 5000 // 4


async def test_steps_kept_by_a_compaction_lose_their_thinking_and_later_ones_keep_it(tmp_path):
    pytest.importorskip("anthropic")
    from assistant.models.anthropic_service import to_anthropic_messages

    # The signatures bind each block to the history before it, which the compaction replaced.
    llm = WorkingLLM(30, window=5000)
    await _read_pages(llm, tmp_path)
    first_after = next(i for i, m in enumerate(llm.sent) if "SUMMARY TEXT" in str(m[1]["content"]))

    def thinking(sent):
        return [m["content"][0].get("type") == "thinking"
                for m in to_anthropic_messages(sent)[1] if m["role"] == "assistant"]

    assert thinking(llm.sent[first_after - 1]) and all(thinking(llm.sent[first_after - 1]))
    assert not any(thinking(llm.sent[first_after]))
    assert thinking(llm.sent[first_after + 1])[-1]


async def test_a_page_whose_text_was_compacted_away_can_be_read_again(tmp_path):
    # An identical read is answered from the turn's cache with "do something different", and three
    # in a row end the turn. Neither may happen for text the model no longer has.
    llm = WorkingLLM(0, pages=[*range(29), 0, 1, 2, 3], window=5000)
    _, events, ran = await _read_pages(llm, tmp_path)
    assert events[-1]["type"] == "done"
    assert ran[-4:] == [0, 1, 2, 3]


async def test_a_failed_summary_does_not_end_the_turn(tmp_path):
    class Refusing(WorkingLLM):
        def stream_chat(self, messages, model, tools=None, **params):
            if tools is None:
                raise RuntimeError("the model declined this request")
            return super().stream_chat(messages, model, tools)

    s, events, ran = await _read_pages(Refusing(20, window=2000), tmp_path)
    assert events[-1]["type"] == "done" and len(ran) == 20
    assert s.compactions == [] and sum(m["role"] == "tool" for m in s.messages) == 20


async def test_no_summary_is_paid_for_when_the_request_itself_fills_the_window(tmp_path):
    llm = WorkingLLM(5, window=2000)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    _, events, _ = await _read_pages(llm, tmp_path, history=history, task="x" * 7900)
    assert events[-1]["type"] == "done"
    assert llm.summarize_calls == []


def test_context_window_extraction_direct_and_nested():
    assert _extract_ctx({"max_position_embeddings": 4096}) == 4096
    assert _extract_ctx({"n_ctx": 2048}) == 2048
    assert _extract_ctx({"text_config": {"max_position_embeddings": 8192}}) == 8192
    assert _extract_ctx({"hidden_size": 1}) is None


def test_read_context_window_from_config_json(tmp_path):
    (tmp_path / "config.json").write_text('{"max_position_embeddings": 32768}')
    assert _read_context_window(tmp_path) == 32768
    assert _read_context_window(tmp_path / "missing") is None  # no file → None

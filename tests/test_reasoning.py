"""Reasoning must reach API clients as reasoning: in a text block it *is* the answer."""

from __future__ import annotations

import time

import pytest

from assistant.models.reasoning import THINK_OPEN, prompt_opens_think, split_reasoning


async def _split(*events):
    async def source():
        for ev in events:
            yield {"type": "text", "content": ev} if isinstance(ev, str) else ev

    out: dict[str, str] = {"reasoning": "", "text": ""}
    kinds = []
    async for ev in split_reasoning(source()):
        kinds.append(ev["type"])
        if ev["type"] in out:
            out[ev["type"]] += ev["content"]
    return out["reasoning"], out["text"], kinds


@pytest.mark.parametrize("size", [1, 3, 200])
async def test_a_reply_that_starts_inside_the_block_is_split_at_its_closing_tag(size):
    # Qwen3.x's prompt ends in <think>, so only </think> ever appears. Claude Code showed
    # "The file shows port 8473.</think> 8473" as the answer. Any chunking has to split the same.
    reply = "The file shows <port> 8473.\n</think>\n\n8473"
    chunks = [reply[i:i + size] for i in range(0, len(reply), size)]
    reasoning, text, _ = await _split(THINK_OPEN, *chunks)
    assert reasoning.strip() == "The file shows <port> 8473."
    assert text == "8473"


@pytest.mark.parametrize("size", [1, 200])
async def test_a_block_the_model_opens_itself_is_split_too(size):
    reply = "\n<think>weighing it</think>\n\nUse the second."
    chunks = [reply[i:i + size] for i in range(0, len(reply), size)]
    assert (await _split(*chunks))[:2] == ("weighing it", "Use the second.")


async def test_tags_quoted_inside_an_answer_stay_in_the_answer():
    answer = "Qwen wraps its scratchpad in <think>…</think> tags."
    assert (await _split(answer))[:2] == ("", answer)


async def test_a_tool_call_straight_out_of_the_block_keeps_the_thought_first():
    # The model may call a tool without closing the block; the thought still precedes the call.
    call = {"type": "tool_calls", "tool_calls": []}
    reasoning, text, kinds = await _split(THINK_OPEN, "I should read it.", call)
    assert (reasoning, text) == ("I should read it.", "")
    assert kinds[-1] == "tool_calls"


async def test_closing_the_split_stream_closes_the_generation():
    # A client disconnect has to reach the engine (N81), through this wrapper as well.
    closed = []

    async def source():
        try:
            while True:
                yield {"type": "text", "content": "word "}
        finally:
            closed.append(True)

    stream = split_reasoning(source())
    await stream.__anext__()
    await stream.aclose()
    assert closed == [True]


def test_only_an_open_block_at_the_end_of_the_prompt_counts():
    assert prompt_opens_think("<|im_start|>assistant\n<think>\n")
    assert not prompt_opens_think("<|im_start|>assistant\n<think>\n\n</think>\n\n")


@pytest.mark.parametrize("before", ["", "<think>"])
async def test_fb20261230b_a_run_of_line_breaks_does_not_freeze_the_backend(before):
    # A model stuck on line breaks: every one of them scanned all the earlier ones, on the event
    # loop, so 200,000 stopped every other client for 7 s.
    t0 = time.perf_counter()
    reasoning, text, _ = await _split(before, *["\n"] * 200_000, "a</think>b" if before else "ab")
    assert time.perf_counter() - t0 < 1.0
    assert (reasoning.strip(), text.strip()) == (("a", "b") if before else ("", "ab"))


async def test_line_breaks_inside_a_thought_and_before_an_answer_are_kept():
    assert await _split("<think>a", "\n", "", "\n", "b</think>") == ("a\n\nb", "", ["reasoning"] * 2)
    assert (await _split("\n", " ", "answer", "\n", "\n", "end"))[1] == "\n answer\n\nend"

"""Contract tests for the Anthropic backend.

The Messages API is mocked at the HTTP layer (SSE bodies), so what's pinned is the translation
both ways — OpenAI-shaped history in, the loop's event vocabulary out — not the SDK's internals.
Skipped when the [anthropic] extra isn't installed.
"""

from __future__ import annotations

import json

import pytest

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

from assistant.models.anthropic_service import (  # noqa: E402 — after the importorskip guard
    AnthropicModelService,
    to_anthropic_messages,
    to_anthropic_tools,
)


def test_parallel_tool_results_return_in_one_user_message():
    # Splitting results across messages trains the model out of parallel tool calls.
    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "read", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "tool", "tool_call_id": "b", "content": "B"},
    ]
    system, msgs = to_anthropic_messages(history)
    assert system == [{"type": "text", "text": "sys"}]
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["a", "b"]


def test_assistant_tool_call_round_trips_with_parsed_input():
    history = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "reading",
            "tool_calls": [
                {
                    "id": "t1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "x"})},
                }
            ],
        },
    ]
    _, msgs = to_anthropic_messages(history)
    assert msgs[1]["content"] == [
        {"type": "text", "text": "reading"},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "x"}},
    ]


def _tool_turn(call_id: str, wire: list[dict]) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function",
                        "function": {"name": "read", "arguments": "{}"}}],
        "anthropic_content": wire,
    }


def test_thinking_replays_verbatim_only_within_the_current_turn():
    # The loop rewrites the previous user message between turns (per-turn context rides it), so
    # an earlier turn's thinking is bound to a history the API will never see again. Inside the
    # current turn the history is append-only and the blocks must go back exactly as received.
    old = [{"type": "thinking", "thinking": "", "signature": "sig-old"},
           {"type": "tool_use", "id": "a", "name": "read", "input": {}}]
    new = [{"type": "thinking", "thinking": "plan", "signature": "sig-new"},
           {"type": "text", "text": "checking"},
           {"type": "tool_use", "id": "b", "name": "read", "input": {}}]
    history = [
        {"role": "user", "content": "first"},
        _tool_turn("a", old),
        {"role": "tool", "tool_call_id": "a", "content": "A"},
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "second"},
        _tool_turn("b", new),
        {"role": "tool", "tool_call_id": "b", "content": "B"},
    ]
    _, msgs = to_anthropic_messages(history)
    assert msgs[1]["content"] == [{"type": "tool_use", "id": "a", "name": "read", "input": {}}]
    assert msgs[5]["content"] == new


def test_tools_map_parameters_to_input_schema():
    schema = {"type": "object", "properties": {"path": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": schema}}]
    assert to_anthropic_tools(tools) == [{"name": "f", "description": "d", "input_schema": schema}]


def _sse(events: list[dict]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def _message_events(blocks: list[dict], stop_reason: str) -> list[dict]:
    usage = {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5}
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {**usage, "output_tokens": 1},
            },
        }
    ]
    for i, block in enumerate(blocks):
        if block["type"] == "text":
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "text", "text": ""}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "text_delta", "text": block["text"]}})
        elif block["type"] == "thinking":
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "thinking", "thinking": "",
                                             "signature": ""}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "thinking_delta", "thinking": block["thinking"]}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "signature_delta",
                                     "signature": block["signature"]}})
        else:
            events.append({"type": "content_block_start", "index": i,
                           "content_block": {"type": "tool_use", "id": block["id"],
                                             "name": block["name"], "input": {}}})
            events.append({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta",
                                     "partial_json": block["partial_json"]}})
        events.append({"type": "content_block_stop", "index": i})
    events.append({"type": "message_delta", "delta": {"stop_reason": stop_reason,
                                                      "stop_sequence": None},
                   "usage": {"output_tokens": 7}})
    events.append({"type": "message_stop"})
    return events


def _service(
    events: list[dict], seen: list[dict] | None = None, betas: list[str] | None = None
) -> AnthropicModelService:
    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        if betas is not None:
            betas.append(request.headers.get("anthropic-beta", ""))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(events)
        )

    client = anthropic.AsyncAnthropic(
        api_key="test",
        base_url="http://test",
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicModelService(client, effort="high", context_cap=200_000)


async def _collect(service, **kw) -> list[dict]:
    return [ev async for ev in service.stream_chat([{"role": "user", "content": "hi"}],
                                                   "claude-test", **kw)]


@pytest.mark.asyncio
async def test_stream_yields_text_then_tool_calls_then_usage():
    service = _service(_message_events(
        [{"type": "text", "text": "ok"},
         {"type": "tool_use", "id": "t1", "name": "read_file", "partial_json": '{"path": "a"}'}],
        "tool_use",
    ))
    events = await _collect(service, max_tokens=1000)
    assert events[0] == {"type": "text", "content": "ok"}
    assert events[1]["type"] == "assistant_content"
    assert events[2] == {"type": "tool_calls",
                         "tool_calls": [{"id": "t1", "name": "read_file",
                                         "arguments": {"path": "a"}}]}
    # Cached tokens count toward context fill — Claude Code compacts on this number.
    assert events[3] == {"type": "usage", "input_tokens": 115, "output_tokens": 7,
                         "finish_reason": "stop"}


@pytest.mark.asyncio
async def test_tool_turn_hands_back_its_thinking_for_replay():
    # Without the signed block the next request of the turn can't show the model its own
    # reasoning; the binding controls must be on so a mismatch degrades instead of 400ing.
    seen: list[dict] = []
    betas: list[str] = []
    service = _service(_message_events(
        [{"type": "thinking", "thinking": "plan", "signature": "sig-1"},
         {"type": "tool_use", "id": "t1", "name": "read_file", "partial_json": '{"path": "a"}'}],
        "tool_use",
    ), seen, betas)
    events = await _collect(service, max_tokens=1000)
    assert events[0] == {"type": "assistant_content", "blocks": [
        {"type": "thinking", "thinking": "plan", "signature": "sig-1"},
        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}},
    ]}
    assert events[1]["type"] == "tool_calls"
    assert seen[0]["thinking"]["block_binding"] == {"prefix_mismatch_behavior": "drop_block"}
    assert "thinking-binding-controls-2026-08-01" in betas[0]


@pytest.mark.asyncio
async def test_truncated_tool_call_is_not_emitted():
    # A tool input cut off at max_tokens parses into a partial object; running it would apply
    # half an edit. The loop must see "length" and no calls.
    service = _service(_message_events(
        [{"type": "tool_use", "id": "t1", "name": "write_file", "partial_json": '{"path": "a"}'}],
        "max_tokens",
    ))
    events = await _collect(service, max_tokens=1000)
    assert [e["type"] for e in events] == ["usage"]
    assert events[0]["finish_reason"] == "length"


@pytest.mark.asyncio
async def test_refusal_raises_instead_of_returning_an_empty_answer():
    service = _service(_message_events([], "refusal"))
    with pytest.raises(RuntimeError, match="declined"):
        await _collect(service)


@pytest.mark.asyncio
async def test_local_engine_params_never_reach_the_api():
    # Sampling params 400 on current models; template kwargs mean nothing remotely.
    seen: list[dict] = []
    service = _service(_message_events([{"type": "text", "text": "x"}], "end_turn"), seen)
    await _collect(service, max_tokens=500, temperature=0.7, concurrent=True,
                   chat_template_kwargs={"enable_thinking": False})
    body = seen[0]
    assert body["max_tokens"] == 500
    assert not {"temperature", "concurrent", "chat_template_kwargs"} & body.keys()
    assert body["cache_control"]["type"] == "ephemeral"

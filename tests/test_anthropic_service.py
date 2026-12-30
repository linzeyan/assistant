"""Contract tests for the Anthropic backend.

The Messages API is mocked at the HTTP layer (SSE bodies), so what's pinned is the translation
both ways — OpenAI-shaped history in, the loop's event vocabulary out — not the SDK's internals.
Skipped when the [anthropic] extra isn't installed.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI

from assistant.api import routes_status

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

from assistant.models.anthropic_service import (  # noqa: E402 — after the importorskip guard
    AnthropicModelService,
    to_anthropic_messages,
    to_anthropic_tools,
)
from assistant.models.per_model_store import PerModelStore  # noqa: E402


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


def _model(model_id: str, efforts: tuple[str, ...], *, adaptive: bool = True) -> dict:
    levels = ("low", "medium", "high", "xhigh", "max")
    return {
        "type": "model", "id": model_id, "display_name": model_id,
        "created_at": "2026-01-01T00:00:00Z", "max_input_tokens": 1_000_000, "max_tokens": 128_000,
        "capabilities": {
            "effort": {"supported": bool(efforts),
                       **{e: {"supported": e in efforts} for e in levels}},
            "thinking": {"supported": True, "types": {"adaptive": {"supported": adaptive},
                                                       "enabled": {"supported": not adaptive}}},
        },
    }


_MODELS = [
    _model("claude-test", ("low", "medium", "high", "xhigh", "max")),
    _model("claude-no-xhigh", ("low", "medium", "high", "max")),
    _model("claude-budget-only", ("low", "medium", "high"), adaptive=False),
]


def _service(
    events: list[dict], seen: list[dict] | None = None, betas: list[str] | None = None, **kw
) -> AnthropicModelService:
    def handler(request):
        if request.method == "GET":
            found = [m for m in _MODELS if request.url.path in ("/v1/models", f"/v1/models/{m['id']}")]
            if request.url.path == "/v1/models":
                return httpx2.Response(200, json={"data": found, "has_more": False,
                                                  "first_id": None, "last_id": None})
            return httpx2.Response(200, json=found[0]) if found else httpx2.Response(404, json={})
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
    return AnthropicModelService(client, **{"effort": "high", "context_cap": 200_000, **kw})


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


@pytest.mark.asyncio
async def test_only_a_history_that_comes_back_is_written_to_the_cache():
    # A write costs twice the input price. A summary of 150,000 tokens is asked for once.
    tool = {"type": "function", "function": {"name": "t"}}
    chat = [{"role": r, "content": "x"} for r in ("user", "assistant", "user")]
    cached = []
    for messages, tools in ((chat[:1], None), (chat[:1], [tool]), (chat, None)):
        seen: list[dict] = []
        service = _service(_message_events([{"type": "text", "text": "x"}], "end_turn"), seen)
        async for _ in service.stream_chat(messages, "claude-test", tools=tools):
            pass
        cached.append("cache_control" in seen[0])
    assert cached == [False, True, True]


async def _sent_effort(model: str, *, service_effort: str = "high", per_model=None, **params) -> str:
    seen: list[dict] = []
    service = _service(_message_events([{"type": "text", "text": "x"}], "end_turn"), seen,
                       effort=service_effort, per_model=per_model)
    async for _ in service.stream_chat([{"role": "user", "content": "hi"}], model, **params):
        pass
    return seen[0]["output_config"]["effort"]


@pytest.mark.asyncio
async def test_models_that_reject_adaptive_thinking_are_not_offered():
    # Every request sends adaptive thinking, so picking one of these fails each turn with a 400.
    ids = [m.id for m in await _service([]).list_models()]
    assert ids == ["claude-test", "claude-no-xhigh"]


@pytest.mark.asyncio
async def test_effort_menu_gets_the_models_own_levels():
    service = _service([])
    assert await service.template_capabilities("claude-no-xhigh") == {
        "thinking": False, "effort": ["low", "medium", "high", "max"]}


@pytest.mark.asyncio
async def test_effort_precedence_conversation_then_model_then_global(tmp_path):
    store = PerModelStore(tmp_path / "s.json")
    assert await _sent_effort("claude-test", per_model=store) == "high"
    store.set("claude-test", {"chat_template_kwargs": {"reasoning_effort": "medium"}})
    assert await _sent_effort("claude-test", per_model=store) == "medium"
    assert await _sent_effort("claude-test", per_model=store,
                              chat_template_overrides={"reasoning_effort": "low"}) == "low"


@pytest.mark.asyncio
async def test_unsupported_effort_steps_down_instead_of_failing_the_turn():
    # The global effort applies to every model; switching to one without that level must work,
    # and must not silently cost more than was asked for.
    assert await _sent_effort("claude-no-xhigh", service_effort="xhigh") == "high"
    assert await _sent_effort("claude-test", service_effort="xhigh") == "xhigh"


@pytest.mark.asyncio
async def test_a_model_that_cannot_be_described_still_gets_its_request():
    assert await _sent_effort("claude-unlisted", service_effort="max") == "max"


@pytest.mark.asyncio
async def test_saved_per_model_max_tokens_wins(tmp_path):
    store = PerModelStore(tmp_path / "s.json")
    store.set("claude-test", {"max_tokens": 2000})
    seen: list[dict] = []
    service = _service(_message_events([{"type": "text", "text": "x"}], "end_turn"), seen,
                       per_model=store)
    await _collect(service, max_tokens=64_000)
    assert seen[0]["max_tokens"] == 2000


async def test_fb20261230c_the_status_page_works_with_the_anthropic_backend():
    # GET /status answered 500, so the app showed its backend as down.
    app = FastAPI()
    app.include_router(routes_status.router)
    app.state.settings = SimpleNamespace(model_backend="anthropic")
    app.state.model_service = AnthropicModelService(
        anthropic.AsyncAnthropic(
            api_key="k",
            max_retries=0,
            http_client=anthropic.DefaultAsyncHttpxClient(
                transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json={"data": []}))
            ),
        ),
        effort="high",
        context_cap=200_000,
    )
    await app.state.model_service.start()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://t") as client:
        answer = await client.get("/status")
    assert answer.status_code == 200
    assert answer.json()["omlx"]["state"] == "connected"
    assert answer.json()["omlx"]["reachable"] is True


async def test_reachable_asks_again_only_after_a_failure_and_never_retries():
    # The app asks GET /status every 5 s and restarts a backend that is slow to answer it.
    answers = [500, 200]
    asked = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        asked.append(request.url.path)
        return httpx2.Response(answers[len(asked) - 1], json={"data": []})

    service = AnthropicModelService(
        anthropic.AsyncAnthropic(
            api_key="k",
            max_retries=8,
            http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
        ),
        effort="high",
        context_cap=200_000,
    )
    assert [await service.reachable() for _ in range(4)] == [False, True, True, True]
    assert len(asked) == 2

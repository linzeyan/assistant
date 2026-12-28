"""Anthropic-compatible shim: ``POST /v1/messages``.

This is what makes Claude Code (ANTHROPIC_BASE_URL) drive the local MLX models. Raw passthrough
to the model service (see compat.py): the Anthropic request (top-level ``system``, content blocks,
tool_use/tool_result) is translated to the service's OpenAI-ish shape, and the service's
``{"type": "text"|"tool_calls"}`` events are framed back as Anthropic message/content-block events
(streaming) or a single Messages response (non-streaming).
"""

from __future__ import annotations

import json
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from assistant.api.compat import (
    anthropic_to_openai_messages,
    anthropic_tools_to_openai,
    effort_default,
    reasoning_overrides,
    resolve_model,
    sampling_params,
)
from assistant.api.sse import with_keepalive
from assistant.models.mlx_engine import ModelLoadError

router = APIRouter(tags=["anthropic-compat"])

# Anthropic error-type by HTTP status (the subset this shim produces). Claude Code reads
# ``error.type`` to decide whether to retry or surface — a bare FastAPI ``{"detail": ...}`` it
# can't interpret, so every failure here MUST wear the Anthropic error envelope (K4).
_ERR_TYPE = {400: "invalid_request_error", 404: "not_found_error", 500: "api_error"}


def _err_body(err_type: str, message: str) -> dict:
    """The Anthropic error envelope shared by the JSON error responses and the in-stream error
    event, so both framings stay byte-identical in shape."""
    return {"type": "error", "error": {"type": err_type, "message": message}}


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status,
                        content=_err_body(_ERR_TYPE.get(status, "api_error"), message))


def _status_of(exc: Exception) -> int:
    """Claude Code retries a 5xx nine times over several minutes before it shows the message, so a
    model that is unknown, can't chat or can't be loaded has to be the client's error."""
    return 400 if isinstance(exc, (ModelLoadError, ValueError)) else 500


def _evt(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("/v1/messages")
async def messages(request: Request):
    service = request.app.state.model_service
    try:
        body = await request.json()
    except Exception:
        return _error(400, "request body must be valid JSON")
    if not body.get("messages"):
        return _error(400, "'messages' is required")
    try:
        model = await resolve_model(service, body.get("model", ""))
        oa_messages = anthropic_to_openai_messages(body.get("system"), body["messages"])
        tools = anthropic_tools_to_openai(body.get("tools"))
    except Exception as exc:  # malformed content blocks / tool schema — a client problem (400)
        return _error(400, f"could not process request: {exc}")
    params = sampling_params(body)
    if "max_tokens" not in params:  # Anthropic requires max_tokens; honour it as the cap
        params["max_tokens"] = body.get("max_tokens", 1024)
    # "think hard" / "ultrathink" arrive as a thinking block with a token budget. A local model
    # spends no such budget, so it's mapped onto its template's own reasoning knobs instead of
    # being dropped — the whole point of pointing Claude Code at this backend.
    overrides = await reasoning_overrides(service, model, body)
    if overrides:
        params["chat_template_overrides"] = overrides
    if effort := await effort_default(service, model, body):
        params["chat_template_kwargs"] = effort
    # As on Anthropic's API, a thinking block only goes to a client that asked for thinking; for
    # the others the reasoning is left out, never mixed into the answer.
    thinking = body.get("thinking")
    show_thinking = isinstance(thinking, dict) and thinking.get("type") in ("enabled", "adaptive")
    mid = f"msg_{uuid.uuid4().hex}"

    if not body.get("stream"):
        text_parts: list[str] = []
        thoughts: list[str] = []
        calls: list[dict] = []
        usage = {"input_tokens": 0, "output_tokens": 0}
        try:
            # concurrent=True: subagent fan-out lands here, so requests on the same model may
            # decode together (native backend's batch lane; other backends ignore the flag).
            async for ev in service.stream_chat(
                oa_messages, model, tools=tools, concurrent=True, split_reasoning=True, **params
            ):
                if ev["type"] == "text":
                    text_parts.append(ev["content"])
                elif ev["type"] == "reasoning":
                    thoughts.append(ev["content"])
                elif ev["type"] == "tool_calls":
                    calls.extend(ev["tool_calls"])
                elif ev["type"] == "usage":
                    usage = {
                        "input_tokens": ev.get("input_tokens", 0),
                        "output_tokens": ev.get("output_tokens", 0),
                    }
        except Exception as exc:
            # Mirror the streaming path's error handling: a generation failure (model won't load,
            # chat-template render, …) becomes a shaped error, not a bare FastAPI 500.
            return _error(_status_of(exc), str(exc))
        content: list[dict] = []
        if show_thinking and thoughts:
            content.append(
                {"type": "thinking", "thinking": "".join(thoughts).strip(), "signature": ""})
        text = "".join(text_parts)
        if text:
            content.append({"type": "text", "text": text})
        for c in calls:
            content.append({
                "type": "tool_use",
                "id": c.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                "name": c.get("name", ""),
                "input": c.get("arguments", {}),
            })
        return {
            "id": mid,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": content,
            "stop_reason": "tool_use" if calls else "end_turn",
            "stop_sequence": None,
            "usage": usage,
        }

    # Count the input up front so message_start carries the real context size — Claude Code reads
    # usage.input_tokens to know how full the window is and to trigger its own compaction. None
    # (backend can't count) → 0, the prior behaviour.
    try:
        input_tokens = await service.count_tokens(oa_messages, model, tools=tools) or 0
    except (ModelLoadError, ValueError) as exc:  # the generation would only fail the same way
        return _error(_status_of(exc), str(exc))
    except Exception:
        input_tokens = 0

    async def event_stream():
        yield _evt("message_start", {
            "type": "message_start",
            "message": {
                "id": mid, "type": "message", "role": "assistant", "model": model,
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        })
        index = 0
        open_block: str | None = None  # "thinking" or "text"
        stop_reason = "end_turn"
        output_tokens = 0
        try:
            async for ev in service.stream_chat(
                oa_messages, model, tools=tools, concurrent=True, split_reasoning=True, **params
            ):
                if ev["type"] == "usage":
                    output_tokens = ev.get("output_tokens", output_tokens)
                    continue
                if ev["type"] in ("text", "reasoning"):
                    kind = "text" if ev["type"] == "text" else "thinking"
                    if not ev["content"] or (kind == "thinking" and not show_thinking):
                        continue
                    if open_block != kind:
                        if open_block:
                            yield _evt("content_block_stop",
                                       {"type": "content_block_stop", "index": index})
                            index += 1
                        block = {"type": kind, kind: ""}
                        if kind == "thinking":
                            block["signature"] = ""
                        yield _evt("content_block_start", {
                            "type": "content_block_start", "index": index, "content_block": block,
                        })
                        open_block = kind
                    yield _evt("content_block_delta", {
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": f"{kind}_delta", kind: ev["content"]},
                    })
                elif ev["type"] == "tool_calls":
                    stop_reason = "tool_use"
                    if open_block:
                        yield _evt("content_block_stop",
                                   {"type": "content_block_stop", "index": index})
                        open_block = None
                        index += 1
                    for c in ev["tool_calls"]:
                        yield _evt("content_block_start", {
                            "type": "content_block_start", "index": index,
                            "content_block": {
                                "type": "tool_use",
                                "id": c.get("id") or f"toolu_{uuid.uuid4().hex[:24]}",
                                "name": c.get("name", ""), "input": {},
                            },
                        })
                        yield _evt("content_block_delta", {
                            "type": "content_block_delta", "index": index,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(
                                    c.get("arguments", {}), ensure_ascii=False),
                            },
                        })
                        yield _evt("content_block_stop",
                                   {"type": "content_block_stop", "index": index})
                        index += 1
        except Exception as exc:
            yield _evt("error", _err_body(_ERR_TYPE[_status_of(exc)], str(exc)))
            return
        if open_block:
            yield _evt("content_block_stop", {"type": "content_block_stop", "index": index})
        yield _evt("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        })
        yield _evt("message_stop", {"type": "message_stop"})

    # Keepalive rides Anthropic's documented ``ping`` event so compat clients (Claude
    # Code) treat silence during queueing/prefill/suppressed tool-call buffering as a
    # live connection instead of a dead one (N81).
    return StreamingResponse(
        with_keepalive(event_stream(), payload=_evt("ping", {"type": "ping"})),
        media_type="text/event-stream",
    )


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    """Anthropic's token-counting endpoint. Claude Code calls it to size a conversation against the
    model's window before sending — without it, it can only guess. Returns the rendered prompt's
    token count (0 when the backend can't count)."""
    service = request.app.state.model_service
    try:
        body = await request.json()
    except Exception:
        return _error(400, "request body must be valid JSON")
    if not body.get("messages"):
        return _error(400, "'messages' is required")
    try:
        model = await resolve_model(service, body.get("model", ""))
        oa_messages = anthropic_to_openai_messages(body.get("system"), body["messages"])
        tools = anthropic_tools_to_openai(body.get("tools"))
    except Exception as exc:  # malformed content blocks / tool schema — a client problem (400)
        return _error(400, f"could not process request: {exc}")
    try:
        count = await service.count_tokens(oa_messages, model, tools=tools)
    except Exception as exc:  # backend failed to count — a server problem (500), not the client's
        return _error(500, str(exc))
    return {"input_tokens": int(count or 0)}

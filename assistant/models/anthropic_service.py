"""Claude through the Anthropic Messages API, behind the ``ModelService`` seam.

The agent loop and the compat routes speak OpenAI-shaped history (``tool_calls`` on the
assistant turn, ``role: "tool"`` results) and consume ``text`` / ``tool_calls`` / ``usage``
events. This module translates both directions so nothing upstream knows the model is remote.

Thinking is replayed within the current turn only. Each thinking block's signature binds it to
the exact history it was produced after, and the loop edits history between turns: per-turn
context rides the latest user message and is gone on the next turn, and compaction rewrites the
head. Inside one turn the history is append-only, so the assistant messages after the latest user
message go back verbatim (``anthropic_content``, the blocks as the API returned them) and older
ones are rebuilt without thinking. A turn that outgrows the window is compacted as well, and the
steps kept from before that lose their ``anthropic_content``. The API accepts thinking dropped as
a leading run, and the reasoning that matters most — between one tool call and the next — is what
survives.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator

import anthropic
from anthropic.types import ModelInfo as ApiModel

from assistant.config import ANTHROPIC_EFFORTS

from .chat_template import closest_effort
from .per_model_store import PerModelStore
from .service import ModelService
from .status import BackendState, BackendStatus
from .types import ModelInfo

log = logging.getLogger(__name__)

# "default" lets the API choose the substitute model per refusal category; on a model without
# fallback support the request just runs alone, so it is safe to send on every request.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

# drop_block rather than error: a binding mismatch here can only be a history edit this module
# didn't foresee, and losing that turn's earlier reasoning (the pre-replay behaviour) beats a 400
# ending an unattended run. Every drop is logged, so the edit still gets found.
_BINDING_BETA = "thinking-binding-controls-2026-08-01"
_THINKING = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}

# One hour, not the default five minutes: an agent turn waits on builds and test runs between
# model calls, and a cold Rust build outlives five minutes. Re-writing a 100k-token prefix after
# every slow tool costs far more than the 1h TTL's higher write price on the small new tail.
_CACHE = {"type": "ephemeral", "ttl": "1h"}

# Used only when a caller sends no max_tokens. Thinking can't be turned off on current models
# and max_tokens caps thinking plus answer together, so a small default truncates real work.
_DEFAULT_MAX_TOKENS = 64000

# Seconds. The app asks GET /status every 5 s and restarts a backend that is slow to answer.
_REACHABLE_FOR = 60


def to_anthropic_messages(messages: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split OpenAI-shaped history into ``(system blocks, Anthropic messages)``."""
    system: list[dict] = []
    out: list[dict] = []
    turn_start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    for i, m in enumerate(messages):
        role = m.get("role")
        content = m.get("content")
        if role == "system" and not out:
            if content:
                system.append({"type": "text", "text": content})
            continue
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": m["tool_call_id"],
                "content": content or "",
            }
            # Every result of one assistant turn goes back in a single user message: results
            # split across messages teach the model to stop making parallel calls.
            last = out[-1] if out else None
            if last and last["role"] == "user" and _only_tool_results(last["content"]):
                last["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            continue
        if role == "assistant":
            if i > turn_start and m.get("anthropic_content"):
                out.append({"role": "assistant", "content": m["anthropic_content"]})
                continue
            blocks: list[dict] = []
            if content:
                blocks.append({"type": "text", "text": content})
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": fn["name"],
                        "input": _parse_arguments(fn.get("arguments")),
                    }
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
            continue
        out.append({"role": role, "content": content if content is not None else ""})
    return system, out


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    out = []
    for t in tools:
        fn = t["function"]
        out.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def _only_tool_results(content) -> bool:
    return isinstance(content, list) and all(b.get("type") == "tool_result" for b in content)


def _wire_content(content) -> list[dict] | None:
    """The response's blocks in request form, or None if any block can't be echoed exactly
    (then the turn is rebuilt from text and tool calls, without its thinking)."""
    out: list[dict] = []
    for b in content:
        if b.type == "thinking":
            # Kept even when the text is empty: the signature alone carries the reasoning.
            out.append({"type": "thinking", "thinking": b.thinking, "signature": b.signature})
        elif b.type == "redacted_thinking":
            out.append({"type": "redacted_thinking", "data": b.data})
        elif b.type == "text":
            if b.text:
                out.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        else:
            return None
    return out


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {"__raw_arguments__": raw}
    return parsed if isinstance(parsed, dict) else {"__raw_arguments__": raw}


def _accepts_adaptive_thinking(model: ApiModel) -> bool:
    return model.capabilities is None or model.capabilities.thinking.types.adaptive.supported


def _supported_efforts(model: ApiModel) -> list[str]:
    if model.capabilities is None:
        return []
    levels = model.capabilities.effort
    return [e for e in ANTHROPIC_EFFORTS if (s := getattr(levels, e)) and s.supported]


class AnthropicModelService(ModelService):
    def __init__(
        self,
        client: anthropic.AsyncAnthropic,
        *,
        effort: str,
        context_cap: int,
        per_model: PerModelStore | None = None,
    ):
        self._client = client
        self._effort = effort
        self._context_cap = context_cap
        self._per_model = per_model
        self._models: dict[str, ApiModel] = {}
        self._status: BackendStatus | None = None
        self._reachable_until = 0.0

    async def start(self) -> BackendStatus:
        # No probe: the first real request reports a bad key just as clearly, and a network
        # round-trip here would slow every backend restart.
        self._status = BackendStatus(
            state=BackendState.CONNECTED,
            detail="Anthropic Messages API",
            base_url=str(self._client.base_url),
        )
        return self._status

    @property
    def status(self) -> BackendStatus | None:
        return self._status

    async def stop(self) -> None:
        await self._client.close()

    async def reachable(self) -> bool:
        if time.monotonic() < self._reachable_until:
            return True
        try:
            await self._client.with_options(max_retries=0, timeout=5).models.list(limit=1)
        except anthropic.APIError:
            return False
        self._reachable_until = time.monotonic() + _REACHABLE_FOR
        return True

    async def list_models(self) -> list[ModelInfo]:
        # Fail soft like the other backends: the GUI must still render without the network.
        try:
            found = [m async for m in self._client.models.list()]
        except anthropic.APIError as exc:
            log.warning("anthropic: listing models failed: %s", exc)
            return []
        self._models.update({m.id: m for m in found})
        return [
            ModelInfo(id=m.id, type="llm", loaded=True, source="anthropic")
            for m in found
            if _accepts_adaptive_thinking(m)
        ]

    async def _describe(self, model: str) -> ApiModel | None:
        if model not in self._models:
            try:
                self._models[model] = await self._client.models.retrieve(model)
            except anthropic.APIError as exc:
                log.warning("anthropic: describing %s failed: %s", model, exc)
                return None
        return self._models[model]

    async def template_capabilities(self, model: str) -> dict:
        info = await self._describe(model)
        return {"thinking": False, "effort": _supported_efforts(info) if info else []}

    async def load(self, model_id: str) -> None:
        return None

    async def unload(self, model_id: str) -> None:
        return None

    async def context_window(self, model: str) -> int | None:
        info = await self._describe(model)
        # Capped: every loop iteration resends the whole history, so planning compaction
        # against the full 1M window would let a single turn cost dollars per call.
        return min((info and info.max_input_tokens) or self._context_cap, self._context_cap)

    def stream_chat(
        self, messages: list[dict], model: str, tools: list[dict] | None = None, **params
    ) -> AsyncIterator[dict]:
        # Only max_tokens and the reasoning effort carry over. Sampling params are rejected by
        # current models, and the batching flag is a local-engine concept.
        max_tokens = params.get("max_tokens")
        effort = (params.get("chat_template_overrides") or {}).get("reasoning_effort")
        if self._per_model is not None:
            max_tokens = self._per_model.generation(model).get("max_tokens") or max_tokens
            effort = effort or self._per_model.chat_template_kwargs(model).get("reasoning_effort")
        return self._stream(messages, model, tools, max_tokens, effort or self._effort)

    async def _stream(
        self,
        messages: list[dict],
        model: str,
        tools: list[dict] | None,
        max_tokens: int | None,
        effort: str,
    ) -> AsyncIterator[dict]:
        info = await self._describe(model)
        if info is not None:
            effort = closest_effort(effort, _supported_efforts(info))
        system, msgs = to_anthropic_messages(messages)
        kwargs: dict = {
            "model": model,
            "max_tokens": max_tokens or _DEFAULT_MAX_TOKENS,
            "messages": msgs,
            "output_config": {"effort": effort},
            "thinking": _THINKING,
            "betas": [_FALLBACK_BETA, _BINDING_BETA],
            "fallbacks": "default",
        }
        # A lone message without tools is a one-off, such as a compaction's summary of a whole
        # history: writing it to the cache would only double its price.
        if tools or len(msgs) > 1:
            kwargs["cache_control"] = _CACHE
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)

        async with self._client.beta.messages.stream(**kwargs) as stream:
            async for ev in stream:
                if ev.type == "text":
                    yield {"type": "text", "content": ev.text}
            final = await stream.get_final_message()

        u = final.usage
        cache_read = u.cache_read_input_tokens or 0
        cache_write = u.cache_creation_input_tokens or 0
        log.info(
            "anthropic: model=%s stop=%s in=%d cache_read=%d cache_write=%d out=%d",
            final.model, final.stop_reason, u.input_tokens, cache_read, cache_write,
            u.output_tokens,
        )
        dropped = getattr(final, "input_transformations", None) or []
        if dropped:
            log.warning("anthropic: replayed thinking dropped by the API: %s", dropped)
        if final.stop_reason == "refusal":
            details = final.stop_details
            category = getattr(details, "category", None) if details else None
            raise RuntimeError(f"the model declined this request (category: {category})")

        calls = [b for b in final.content if b.type == "tool_use"]
        # A tool input cut off by max_tokens still parses into a partial object; running it
        # would act on half an edit. Leave the calls out and let the loop report the truncation.
        if calls and final.stop_reason != "max_tokens":
            wire = _wire_content(final.content)
            if wire is not None:
                yield {"type": "assistant_content", "blocks": wire}
            yield {
                "type": "tool_calls",
                "tool_calls": [
                    {"id": b.id, "name": b.name, "arguments": _parse_arguments(b.input)}
                    for b in calls
                ],
            }
        yield {
            "type": "usage",
            # Total prompt size, cached or not: the compat route reports this to Claude Code as
            # context fill, and cached tokens fill the window just the same.
            "input_tokens": u.input_tokens + cache_read + cache_write,
            "output_tokens": u.output_tokens,
            "finish_reason": "length" if final.stop_reason == "max_tokens" else "stop",
        }

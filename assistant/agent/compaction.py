"""Conversation compaction (spring1 S6).

Long sessions — especially Telegram chats that run for days — grow until they exceed the
local model's context window. When the estimated footprint crosses ``window - reserve``,
the oldest turns are summarized by one LLM call into a compact brief, the most-recent turns
are kept verbatim, and the live ``messages`` list is rebuilt as ``[system, summary, recent]``.
A single turn can outgrow the window too, so the loop also asks after each round of tool calls;
then the turn's first steps join the summary and ``recent`` is ``[its request, latest steps]``.

Two correctness invariants:
- **Tool exchanges stay whole**: the boundary between summarized and kept messages is aligned
  back to a turn start (a user message), or inside the current turn to an assistant message, so
  an assistant ``tool_calls`` message and its ``tool`` results are never separated.
- **No data loss**: the original messages a compaction replaced are archived on
  ``session.compactions`` (recoverable from disk); an empty/failed summary aborts the
  compaction rather than dropping history.

The model's context window is auto-detected (``llm.context_window``) with a config fallback.
"""

from __future__ import annotations

import logging
import time

from .llm_client import AsyncLLM
from .session import Session
from .tokens import estimate_messages_tokens

log = logging.getLogger(__name__)

_SUMMARY_SYS = (
    "You compress earlier parts of a conversation into a faithful, terse brief that lets the "
    "assistant continue seamlessly. Preserve concrete facts, file paths, decisions, and open "
    "tasks. Do not invent anything. Output only the requested Markdown sections."
)

_SUMMARY_USER = """Summarize the earlier conversation below into EXACTLY these Markdown sections, terse and factual:

## Goal
## Constraints
## Progress
## Key decisions
## Next steps

Earlier conversation:
{transcript}"""

SUMMARY_TAG = "<conversation-summary reference-only>"
_SUMMARY_BANNER = (
    SUMMARY_TAG + "\n"
    "{what} were compacted to fit the context window. Summary of what came before:\n\n"
    "{summary}\n"
    "</conversation-summary>"
)

# An edit's whole new file does not belong in the brief; a path, a command or a plan does.
_ARGUMENT_CHARS = 1000


class CompactionManager:
    """Threshold-triggered conversation summarizer that never splits a tool exchange."""

    def __init__(
        self,
        llm: AsyncLLM,
        *,
        context_window_fallback: int,
        reserve_tokens: int,
        keep_recent_tokens: int,
    ):
        self._llm = llm
        self._fallback = context_window_fallback
        self._reserve = reserve_tokens
        self._keep_recent = keep_recent_tokens

    async def maybe_compact(self, session: Session, model: str | None) -> dict | None:
        """Compact only if the conversation exceeds ``window - reserve``. Returns a
        ``compaction`` event dict when it compacted, else None."""
        if not model:
            return None
        window = await self._window(model)
        if estimate_messages_tokens(session.messages) <= window - self._reserve:
            return None
        return await self._compact(session, model, window)

    async def maybe_compact_turn(self, session: Session, model: str) -> dict | None:
        """``maybe_compact`` between two rounds of a running turn, whose own first steps may be
        summarized. A summary that fails leaves the turn as it was."""
        window = await self._window(model)
        if estimate_messages_tokens(session.messages) <= window - self._reserve:
            return None
        try:
            return await self._compact(session, model, window, in_turn=True)
        except Exception:
            log.warning("compaction inside a turn failed: session=%s", session.id, exc_info=True)
            return None

    async def force_compact(self, session: Session, model: str | None) -> dict | None:
        """Compact regardless of the threshold (manual ``/compact``). Returns the event dict,
        or None when there is nothing old enough to safely summarize."""
        if not model:
            return None
        return await self._compact(session, model, await self._window(model))

    async def _window(self, model: str) -> int:
        return await self._llm.context_window(model) or self._fallback

    async def _compact(
        self, session: Session, model: str, window: int, in_turn: bool = False
    ) -> dict | None:
        plan = self._plan_turn(session.messages, window) if in_turn else self._plan(session.messages)
        if plan is None:
            return None
        system, older, recent = plan
        summary = await self._summarize(older, model)
        if not summary:
            return None  # model returned nothing — never drop history on an empty summary
        tokens_before = estimate_messages_tokens(session.messages)
        dropped = [m for m in older if m is not recent[0]]
        what = "Earlier turns"
        if len(dropped) < len(older):
            what += " and the first steps of the request below"
        summary_msg = {"role": "user", "content": _SUMMARY_BANNER.format(what=what, summary=summary)}
        # A reply's thinking is signed for the history before it, which is what just changed.
        kept = [{k: v for k, v in m.items() if k != "anthropic_content"} for m in recent]
        session.messages = [*system, summary_msg, *kept]
        tokens_after = estimate_messages_tokens(session.messages)
        session.compactions.append(
            {
                "summary": summary,
                "dropped": dropped,  # archived verbatim — nothing is lost
                "dropped_count": len(dropped),
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "at": time.time(),
            }
        )
        return {
            "type": "compaction",
            "dropped": len(dropped),
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "context_window": window,
        }

    @staticmethod
    def _split(messages: list[dict]) -> tuple[list, list]:
        n = 1 if messages and messages[0].get("role") == "system" else 0
        return messages[:n], messages[n:]

    @staticmethod
    def _cut(body: list[dict], keep: int) -> int | None:
        """Where the last ``keep`` tokens of ``body`` begin; None when it has fewer."""
        acc = 0
        for i in range(len(body) - 1, -1, -1):
            acc += estimate_messages_tokens([body[i]])
            if acc >= keep:
                return i
        return None

    def _plan(self, messages: list[dict]) -> tuple[list, list, list] | None:
        """Split into (system, older-to-summarize, recent-to-keep). Returns None when no
        clean, worthwhile split exists."""
        system, body = self._split(messages)
        cut = self._cut(body, self._keep_recent)
        if cut is None:
            return None  # whole body fits in keep-recent — nothing old enough to drop
        # Move the boundary BACK to the nearest turn start (user message), so `recent` keeps
        # whole turns and no tool_calls/tool pair is split by the summary.
        while cut > 0 and body[cut].get("role") != "user":
            cut -= 1
        older, recent = body[:cut], body[cut:]
        if not older or not recent:
            return None
        return system, older, recent

    def _plan_turn(self, messages: list[dict], window: int) -> tuple[list, list, list] | None:
        """``_plan`` for a turn under way, cut between any two steps. The turn's request is always
        in ``recent``, and also in ``older`` when its first steps are, to say what they were for."""
        system, body = self._split(messages)
        # A quarter of the window: the turn goes on from these steps, and what a file said a
        # moment ago is not in the summary.
        cut = self._cut(body, max(self._keep_recent, window // 4))
        if cut is None:
            return None
        while body[cut].get("role") == "tool":
            cut -= 1
        request = max(i for i, m in enumerate(body) if m.get("role") == "user")
        older, recent = body[:cut], body[cut:]
        if cut > request:
            recent = [body[request], *recent]
        if estimate_messages_tokens([m for m in older if m is not recent[0]]) < window // 8:
            return None  # would cost a model call after every step and free next to nothing
        return system, older, recent

    async def _summarize(self, older: list[dict], model: str) -> str:
        messages = [
            {"role": "system", "content": _SUMMARY_SYS},
            {"role": "user", "content": _SUMMARY_USER.format(transcript=self._render(older))},
        ]
        parts: list[str] = []
        async for ev in self._llm.stream_chat(messages, model, tools=None):
            if ev.get("type") == "text":
                parts.append(ev["content"])
        return "".join(parts).strip()

    @staticmethod
    def _render(messages: list[dict]) -> str:
        lines = []
        for m in messages:
            content = m.get("content") or ""
            tcs = m.get("tool_calls")
            if tcs:
                calls = ", ".join(
                    f"{fn.get('name', '?')}({fn.get('arguments', '')[:_ARGUMENT_CHARS]})"
                    for fn in (tc.get("function", {}) for tc in tcs)
                )
                content = f"{content} [tool calls: {calls}]".strip()
            lines.append(f"{m.get('role', '?')}: {content}")
        return "\n".join(lines)

"""Separates a reply's reasoning from its answer while it streams.

The product's own surfaces show reasoning through a ``<think>`` display convention and split it
themselves. An API client can't: to Claude Code, scratchpad text left in a text block *is* the
answer. The ``/v1/*`` routes therefore ask the model service for reasoning as its own events.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing

_OPEN, _CLOSE = "<think>", "</think>"

# Emitted ahead of the first token when the rendered prompt already ends in ``<think>``: such a
# reply starts inside the block, and only its closing tag ever appears.
THINK_OPEN = {"type": "think_open"}


def prompt_opens_think(prompt: str) -> bool:
    return prompt.rstrip().endswith(_OPEN)


def _held(text: str, tag: str) -> int:
    """How many trailing characters of ``text`` may be the start of ``tag``."""
    longest = min(len(tag) - 1, len(text))
    return next((n for n in range(longest, 0, -1) if tag.startswith(text[-n:])), 0)


async def split_reasoning(events: AsyncIterator[dict]) -> AsyncIterator[dict]:
    """Re-label the reasoning part of a reply's ``text`` events as ``reasoning`` events.

    Only a block that opens the reply counts. An answer may quote the tags, and cutting there
    would lose the rest of it."""
    pending = ""
    blank: list[str] = []  # white space that nothing has followed yet, kept out of every scan
    state = "start"  # start → thinking → closed → answer, or start → answer

    def flush() -> list[dict]:
        nonlocal pending
        text, pending = pending, ""
        blank.clear()
        kind = "reasoning" if state == "thinking" else "text"
        return [{"type": kind, "content": text}] if text.strip() else []

    async with aclosing(events):
        async for ev in events:
            if ev["type"] == THINK_OPEN["type"]:
                state = "thinking"
                continue
            if ev["type"] != "text":
                for out in flush():
                    yield out
                yield ev
                continue
            if state != "answer" and not pending and not ev["content"].strip():
                blank.append(ev["content"])
                continue
            pending = "".join(blank) + pending + ev["content"]
            blank.clear()
            if state == "start":
                head = pending.lstrip()
                if head.startswith(_OPEN):
                    state, pending = "thinking", head[len(_OPEN):]
                elif _OPEN.startswith(head):
                    continue
                else:
                    state = "answer"
            if state == "thinking":
                thought, closed, rest = pending.partition(_CLOSE)
                if closed:
                    if thought.strip():
                        yield {"type": "reasoning", "content": thought}
                    state, pending = "closed", rest
                else:
                    keep = _held(pending, _CLOSE)
                    ready = pending[: len(pending) - keep]
                    if ready.strip():
                        yield {"type": "reasoning", "content": ready}
                        pending = pending[len(ready):]
            if state == "closed":
                pending = pending.lstrip()
                if pending:
                    state = "answer"
            if state == "answer" and pending:
                yield {"type": "text", "content": pending}
                pending = ""
        for out in flush():
            yield out

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from assistant.agent.seen_addresses import SeenAddresses
    from assistant.agent.subagents import SubagentRunner
    from assistant.images.service import MediaService
    from assistant.memory.provider import MemoryProvider
    from assistant.models.mlx_audio import AudioService
    from assistant.models.mlx_video import VideoService
    from assistant.models.mlx_vlm import VisionService
    from assistant.skills.discovery import SkillStore


@dataclass
class ToolResult:
    ok: bool
    content: str


@dataclass
class ToolContext:
    """Ambient context handed to every tool invocation. ``skills``/``memory`` are
    optional so unit tests (and Phase 1/2 callers) can build a context with just a
    cwd; the skill/memory tools degrade gracefully when they're absent."""

    cwd: Path
    skills: "SkillStore | None" = None
    memory: "MemoryProvider | None" = None
    images: "MediaService | None" = None
    vision: "VisionService | None" = None
    audio: "AudioService | None" = None
    video: "VideoService | None" = None
    # Sync, thread-safe progress sink set by the agent loop for each tool run: a long tool
    # (e.g. video denoising in a worker thread) calls on_progress(fraction, label) and the
    # loop surfaces each tick as a tool_progress event. None when nothing consumes progress.
    on_progress: "Callable[[float, str], None] | None" = None
    # Where over-budget tool output is spilled in full (S4); None = bound in place, no spill.
    output_spill_dir: Path | None = None
    # The chat model driving the current turn, set per run by the agent loop — lets a tool
    # that spawns model work (spawn_subagents) target the conversation's own model.
    model: str | None = None
    # Subagent fan-out runner (N105). None in subagent children, which both hides the
    # spawn_subagents tool from their schema (check_fn) and blocks recursion at call time.
    subagents: "SubagentRunner | None" = None
    # Directories outside ``cwd`` that tools may read without asking: the backend's own media
    # output and the Telegram inbox. The user's generated or uploaded files live there, and a
    # prompt before every view of them would teach the user to approve blindly.
    read_roots: tuple[Path, ...] = ()
    # The run's approver and an event sink, set per run by the agent loop. A subagent child
    # asks through the parent's approver, and an interactive request the child raises is
    # forwarded through ``on_event`` to the parent's stream — the human the parent asks.
    approver: object | None = None
    on_event: "Callable[[dict], None] | None" = None
    # Web addresses this conversation did not get from the model, set per run by the agent loop:
    # fetch_url asks before it opens any other. None = nothing is known, so every one asks.
    addresses: "SeenAddresses | None" = None


def outside_reach(raw: object, ctx: ToolContext) -> bool:
    """True when ``raw`` (a path argument as the model wrote it) resolves outside the workspace
    and every read root. Resolved through realpath so ``../`` and symlinks count as outside."""
    if not isinstance(raw, str) or not raw:
        return False
    p = Path(raw).expanduser()
    target = Path(os.path.realpath(p if p.is_absolute() else ctx.cwd / p))
    for root in (ctx.cwd, *ctx.read_roots):
        r = Path(os.path.realpath(root))
        if target == r or r in target.parents:
            return False
    return True


def service_available(attr: str) -> "Callable[[ToolContext], bool]":
    """Build a schema-gate predicate for a tool that needs the ``ctx.<attr>`` media service.

    The tool is offered to the model only when that service exists and reports ``available()`` —
    a capability check (the dep is importable), so an unloaded/uninstalled vision/audio/video
    backend never appears in the schema, can't be called, and so can't fail at runtime (death
    mode 3). It does NOT hide a tool whose model merely isn't loaded yet: ``available()`` is True
    as long as the backend can load one on demand."""

    def check(ctx: "ToolContext") -> bool:
        svc = getattr(ctx, attr, None)
        return svc is not None and svc.available()

    return check


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema for the function arguments
    handler: Callable[[dict, ToolContext], Awaitable[ToolResult]]
    needs_approval: bool = False
    toolset: str = "core"
    # Optional schema-time availability gate (G/S13): when set and it returns False for the turn's
    # context, the tool is omitted from the schema sent to the model. None = always offered.
    check_fn: "Callable[[ToolContext], bool] | None" = None
    # Per-call approval gate for a tool that is safe in general but not for every argument
    # (read_file outside the workspace). True = this call needs approval like a mutating tool.
    approval_when: "Callable[[dict, ToolContext], bool] | None" = None

    def to_openai(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

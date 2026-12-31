"""File-oriented coding tools: read / write / edit / glob / grep.

Implemented in pure Python (no rg/fd dependency) so the assistant works on any
end-user machine. write_file and edit_file are approval-gated because they mutate
the filesystem; the read-only tools ask only when they reach outside the workspace.
"""

from __future__ import annotations

import asyncio
import codecs
import io
import os
import re
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from functools import cache
from itertools import takewhile
from pathlib import Path, PurePath

from .base import ToolContext, ToolResult, outside_reach
from .output_bounding import bound_text
from .registry import registry

_MAX_READ = 100_000
_MAX_MATCHES = 200
_SNIFF = 8192


def _resolve(path: str, ctx: ToolContext) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (ctx.cwd / p)


def _too_broad(root: Path) -> bool:
    # "/" is what a Finder-launched backend inherits as its cwd, and home holds ~/.ssh,
    # shell profiles and LaunchAgents: as a write root either one confines nothing.
    return root == Path("/") or root == Path(os.path.realpath(Path.home()))


def _inside_workspace(path: str, ctx: ToolContext) -> Path | None:
    """Where a mutating tool may write, or None when the path leaves the workspace — or
    when the workspace is "/" or the home directory, which contain everything.

    Only the two tools that change files ask this. Reads outside the workspace are not
    refused but asked about (``approval_when`` on the read tools): checking ``~/.config``
    or a sibling checkout is ordinary, but it should be the human's call.

    It exists because ``approval_rules`` cannot express it. A rule's resource glob
    matches the path as the model wrote it, so a deny on ``/Users/*/.ssh/*`` is
    silent about ``../../.ssh/config`` — the same file by another name. Once a rule
    pre-authorises ``edit_file`` so the agent can work unattended, this function is
    the only thing standing between "edit a file in the project" and "edit any file
    on the machine". Resolved through ``os.path.realpath`` so a symlink pointing out
    of the tree is caught as well.
    """
    target = Path(os.path.realpath(_resolve(path, ctx)))
    root = Path(os.path.realpath(ctx.cwd))
    if _too_broad(root):
        return None
    return target if target == root or root in target.parents else None


def _write_refusal(path: str, ctx: ToolContext) -> str:
    root = Path(os.path.realpath(ctx.cwd))
    if _too_broad(root):
        return (
            f"refusing to write: the workspace is {root}, which is too broad to confine "
            "writes — switch to a project directory (/cd in Telegram, or workspace_dir)"
        )
    return f"outside the workspace ({ctx.cwd}): {path}"


def _glob_escapes(args: dict, ctx: ToolContext) -> bool:
    pattern = args.get("pattern")
    if not isinstance(pattern, str):
        return False
    parts = PurePath(pattern).parts
    return PurePath(pattern).is_absolute() or ".." in parts or pattern.startswith("~")


@registry.tool(
    name="read_file",
    description="Read a UTF-8 text file and return its contents.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    },
    approval_when=lambda args, ctx: outside_reach(args.get("path"), ctx),
)
async def read_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _resolve(args["path"], ctx)
    if not p.is_file():
        return ToolResult(False, f"not a file: {p}")
    data = await asyncio.to_thread(p.read_text, errors="replace")
    # Keep both ends of a large file (head-only dropped the tail). No spill: the file itself
    # is the full copy on disk — the marker reports the true size so the agent knows.
    return ToolResult(True, bound_text(data, limit=_MAX_READ, label="read"))


@registry.tool(
    name="write_file",
    description="Create or overwrite a text file with the given content.",
    parameters={
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    },
    needs_approval=True,
)
async def write_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _inside_workspace(args["path"], ctx)
    if p is None:
        return ToolResult(False, _write_refusal(args["path"], ctx))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(args["content"])
    return ToolResult(True, f"wrote {len(args['content'])} chars to {p}")


def _lines_resembling(text: str, old: str, limit: int = 5) -> str:
    """`n: line` for each line holding the stripped first line of `old`.

    Matched stripped, and on the first line only, because that is what an anchor that failed
    over indentation or over a later line still has right — matching the whole snippet would
    find nothing, which is the situation being reported.
    """
    wanted = old.strip().splitlines()[0].strip() if old.strip() else ""
    if not wanted:
        return ""
    hits = [f"{n}: {line}" for n, line in enumerate(text.splitlines(), 1) if wanted in line]
    return "\n".join(hits[:limit])


@registry.tool(
    name="edit_file",
    description="Replace a unique snippet of text in a file with new text.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string", "description": "Existing text; must be unique."},
            "new": {"type": "string"},
        },
        "required": ["path", "old", "new"],
    },
    needs_approval=True,
)
async def edit_file(args: dict, ctx: ToolContext) -> ToolResult:
    p = _inside_workspace(args["path"], ctx)
    if p is None:
        return ToolResult(False, _write_refusal(args["path"], ctx))
    if not p.is_file():
        return ToolResult(False, f"not a file: {p}")
    text = p.read_text(errors="replace")
    old = args["old"]
    count = text.count(old)
    # Both failures below report *where*, because a model told only that its anchor failed
    # retries the identical call: observed three times in a row on one edit, which is a wedged
    # turn rather than a mistake it can recover from. The near-miss lines are what let it fix
    # the call — the anchor is nearly always right except for leading whitespace it dropped,
    # which is also what turns a unique anchor into an ambiguous one.
    if count == 0:
        near = _lines_resembling(text, old)
        if near:
            return ToolResult(
                False,
                "old snippet not found. These lines hold its first line — the difference is "
                f"probably leading whitespace, or a later line that has changed:\n{near}",
            )
        return ToolResult(False, "old snippet not found, and no line resembles its first")
    if count > 1:
        return ToolResult(
            False,
            f"old snippet is not unique ({count} occurrences). Sending it again unchanged will "
            "fail again: put back the leading whitespace, or extend the snippet with the line "
            f"above or below it.\n{_lines_resembling(text, old)}",
        )
    p.write_text(text.replace(old, args["new"], 1))
    return ToolResult(True, f"edited {p}")


@registry.tool(
    name="glob",
    description="List files matching a glob pattern under the workspace.",
    parameters={
        "type": "object",
        "properties": {"pattern": {"type": "string"}},
        "required": ["pattern"],
    },
    approval_when=_glob_escapes,
)
async def glob_files(args: dict, ctx: ToolContext) -> ToolResult:
    asked = _glob_escapes(args, ctx)
    folder_outside = cache(lambda folder: outside_reach(str(folder), ctx))
    skipped: list[Path] = []

    def outside(p: Path) -> bool:
        return not asked and p != ctx.cwd and folder_outside(p.parent)

    matches = await _search(
        lambda paths: sorted(map(str, _without(paths, outside, skipped))),
        ctx.cwd.glob(args["pattern"]),
    )
    return ToolResult(True, _with_skipped(matches[:_MAX_MATCHES], skipped))


def _without(
    paths: Iterator[Path], outside: Callable[[Path], bool], skipped: list[Path]
) -> Iterator[Path]:
    for p in paths:
        if outside(p):
            skipped.append(p)
        else:
            yield p


def _with_skipped(found: list[str], skipped: list[Path]) -> str:
    text = "\n".join(found) or "(no matches)"
    if not skipped:
        return text
    return (
        f"{text}\n[{len(skipped)} skipped: a link leads outside the workspace. Naming the file "
        "(read_file, or grep with its path) asks the user for approval.]"
    )


async def _search(fn, paths: Iterator[Path]):
    """``fn(paths)`` in a worker thread, with ``paths`` running dry once the turn is cancelled."""
    stop = threading.Event()
    try:
        return await asyncio.to_thread(fn, takewhile(lambda _: not stop.is_set(), paths))
    finally:
        stop.set()


def _is_file(p: Path) -> bool:
    """``is_file()`` raises rather than returning False on a path this process can't stat at all
    (macOS system paths like /usr/sbin/weakpass_edit, other users' directories). Unguarded, a
    single such entry anywhere under the root aborted the whole search — the caller got an error
    instead of the matches from every readable file."""
    try:
        return p.is_file()
    except OSError:
        return False


@registry.tool(
    name="grep",
    description="Search file contents for a regular expression.",
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string"},
            "path": {
                "type": "string",
                "description": "File or directory to search (defaults to the workspace).",
            },
        },
        "required": ["pattern"],
    },
    approval_when=lambda args, ctx: outside_reach(args.get("path"), ctx),
)
async def grep(args: dict, ctx: ToolContext) -> ToolResult:
    try:
        rx = re.compile(args["pattern"])
    except re.error as exc:
        return ToolResult(False, f"bad regex: {exc}")
    root = _resolve(args["path"], ctx) if args.get("path") else ctx.cwd
    files = iter([root]) if _is_file(root) else root.rglob("*")
    # A root outside the workspace was approved to get here.
    reach = replace(ctx, read_roots=(*ctx.read_roots, root))
    skipped: list[Path] = []

    def outside(p: Path) -> bool:
        return os.path.islink(p) and _is_file(p) and outside_reach(str(p), reach)

    hits = await _search(lambda paths: _grep(rx, _without(paths, outside, skipped)), files)
    return ToolResult(True, _with_skipped(hits, skipped))


def _grep(rx: re.Pattern, paths: Iterator[Path]) -> list[str]:
    hits: list[str] = []
    for f in paths:
        text = _text_or_none(f)
        if text is None:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                hits.append(f"{f}:{i}: {line.strip()[:200]}")
                if len(hits) >= _MAX_MATCHES:
                    hits.append("...[truncated]")
                    return hits
    return hits


def _text_or_none(f: Path) -> str | None:
    """The file as text, or None for a directory or a binary / unreadable file. A binary is
    recognised from its first bytes, so a large one is never read whole."""
    if not _is_file(f):
        return None
    try:
        with open(f, "rb") as fh:
            head = fh.read(_SNIFF)
            if b"\x00" in head:
                return None
            codecs.getincrementaldecoder("utf-8")().decode(head)
            data = head + fh.read()
        return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        return None

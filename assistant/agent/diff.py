"""Turn-scoped unified diff of the files a turn changed.

The agent loop snapshots each write_file/edit_file target's bytes before its first touch
in a turn and reads them again after the turn; this module turns those before/after pairs
into a readable unified diff plus a summary, so a gateway can return "what changed" to the
user (Spring 2 P2/P3 — code results are a first-class result, not just text).

Git-free on purpose: it diffs exactly the files the agent's edit tools touched, so it works
in any workspace and never includes pre-existing unrelated changes.
"""

from __future__ import annotations

import difflib
import os
from dataclasses import dataclass, field
from pathlib import Path

# Cap the assembled diff so a huge generated file can't blow up the payload (or a chat
# message). The full files are still on disk; this is only the returned summary view.
_MAX_DIFF_CHARS = 100_000
_BINARY_SNIFF = 8000
_MAX_BINARY_COPY = 1_000_000
MAX_TEXT_COPY = 16_000_000
MAX_TURN_COPY = 64_000_000


@dataclass(frozen=True)
class Unread:
    """Stands in for a file too big to hold in memory just to compare it with itself."""

    size: int
    mtime_ns: int
    why: str  # "binary" | "too large"


Snapshot = bytes | Unread | None


def read_snapshot(path: Path, room: int | None = None) -> Snapshot:
    """The file's bytes; ``None`` when it can't be read; ``Unread`` when it is a big binary or a
    huge text file, neither of which the diff would show, or has more than ``room`` bytes."""
    limit = MAX_TEXT_COPY if room is None else min(room, MAX_TEXT_COPY)
    try:
        with open(path, "rb") as f:
            st = os.fstat(f.fileno())
            head = f.read(_BINARY_SNIFF)
            if st.st_size > _MAX_BINARY_COPY and _is_binary(head):
                return Unread(st.st_size, st.st_mtime_ns, "binary")
            if st.st_size > limit:
                return Unread(st.st_size, st.st_mtime_ns, "too large")
            return head + f.read()
    except OSError:
        return None


def read_snapshots(paths: dict[str, Path]) -> dict[str, Snapshot]:
    """``read_snapshot`` of each path, holding at most ``MAX_TURN_COPY`` bytes in total."""
    room = MAX_TURN_COPY
    out: dict[str, Snapshot] = {}
    for key, path in paths.items():
        out[key] = snap = read_snapshot(path, room)
        if isinstance(snap, bytes):
            room -= len(snap)
    return out


def read_after(before: dict[str, Snapshot]) -> dict[str, Snapshot]:
    """The files now, each in the form its ``before`` has, so an untouched one compares equal."""
    after: dict[str, Snapshot] = {}
    room = MAX_TURN_COPY
    for key, was in before.items():
        # The size it had is always allowed: running out of room must not make it look changed.
        limit = 0 if isinstance(was, Unread) else max(room, len(was or b""))
        now = read_snapshot(Path(key), limit)
        after[key] = was if now == was else now
        if after[key] is not was and isinstance(now, bytes):
            room -= len(now)
    return after


@dataclass
class FileChange:
    path: str
    status: str  # "added" | "modified" | "deleted"
    additions: int
    deletions: int


@dataclass
class TurnChanges:
    files: list[FileChange] = field(default_factory=list)
    diff: str = ""

    @property
    def total_additions(self) -> int:
        return sum(f.additions for f in self.files)

    @property
    def total_deletions(self) -> int:
        return sum(f.deletions for f in self.files)

    def summary(self) -> str:
        n = len(self.files)
        return (
            f"{n} file{'s' if n != 1 else ''} changed "
            f"(+{self.total_additions}/-{self.total_deletions})"
        )


def _is_binary(b: bytes) -> bool:
    return b"\x00" in b[:_BINARY_SNIFF]


def _status(before: Snapshot, after: Snapshot) -> str:
    if before is None:
        return "added"
    if after is None:
        return "deleted"
    return "modified"


def build_turn_changes(
    snapshots: dict[str, tuple[Snapshot, Snapshot]],
) -> TurnChanges:
    """Build a unified diff from ``path -> (before, after)`` snapshots.

    ``before is None`` means the file was created this turn; ``after is None`` means it was
    removed. Net-unchanged and binary files are recorded in the summary but not diffed.
    """
    changes = TurnChanges()
    parts: list[str] = []
    for path in sorted(snapshots):
        before, after = snapshots[path]
        if before == after:
            continue  # touched but net-unchanged (e.g. write of identical content)
        status = _status(before, after)
        unread = next((s for s in (after, before) if isinstance(s, Unread)), None)
        if unread is not None:
            changes.files.append(FileChange(path, status, 0, 0))
            parts.append(f"# {path} ({status}, {unread.why} — not shown)")
            continue
        if (before and _is_binary(before)) or (after and _is_binary(after)):
            changes.files.append(FileChange(path, status, 0, 0))
            parts.append(f"# {path} ({status}, binary — not shown)")
            continue
        before_lines = (before or b"").decode("utf-8", "replace").splitlines(keepends=True)
        after_lines = (after or b"").decode("utf-8", "replace").splitlines(keepends=True)
        ud = list(
            difflib.unified_diff(
                before_lines, after_lines, fromfile=f"a/{path}", tofile=f"b/{path}"
            )
        )
        adds = sum(1 for ln in ud if ln.startswith("+") and not ln.startswith("+++"))
        dels = sum(1 for ln in ud if ln.startswith("-") and not ln.startswith("---"))
        changes.files.append(FileChange(path, status, adds, dels))
        parts.append("".join(ud))

    diff = "\n".join(p for p in parts if p)
    if len(diff) > _MAX_DIFF_CHARS:
        diff = diff[:_MAX_DIFF_CHARS] + "\n… (diff truncated)"
    changes.diff = diff
    return changes

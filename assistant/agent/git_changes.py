"""Discover shell-touched file changes for the turn diff, via git.

write/edit tools snapshot their own targets (loop._snapshot_before_edit); the bash tool can
touch anything, so we lean on git to find what changed during the turn. Bounded and
turn-scoped: on the first bash call we record the set of already-dirty files and snapshot
their bytes (their true "before"); at turn end we look at what's dirty now and feed each
changed file's before/after into the same diff builder. A file that was clean before bash uses
its committed content as "before" (correct — clean means working == HEAD); a new untracked
file has no "before" (it's an addition).

git is optional: outside a repo this captures nothing and the write/edit diff still works.

These git calls run before the approved bash command, on a repo the agent may have just
cloned, so they must not execute anything the repo's own .git names: fsmonitor and the hooks
folder are switched off per call, missing objects are not fetched, submodules are not looked
into, blobs are read with cat-file (no textconv), and a repo whose own config defines hooks,
filter or diff drivers is not snapshotted at all.
"""

from __future__ import annotations

import os
import selectors
import subprocess
from pathlib import Path

from . import diff
from .diff import Snapshot, Unread

_TIMEOUT = 10


# Keys whose value is a command `git status` (clean/process, hook) or a diff (textconv/command)
# would run. Global config is the user's own and stays trusted — git-lfs installs its filter there.
_COMMAND_KEYS = (
    r"^(filter\..*\.(clean|smudge|process)|diff\..*\.(textconv|command)|hook\..*\.command)$"
)

_GIT = ["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null"]


def _env() -> dict[str, str]:
    return {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": ""}


def _git(cwd, *args: str, text: bool = True, input: str | None = None):
    return subprocess.run(
        [*_GIT, "-C", str(cwd), *args],
        env=_env(),
        capture_output=True,
        text=text,
        input=input,
        timeout=_TIMEOUT,
    )


def repo_root(cwd) -> Path | None:
    try:
        r = _git(cwd, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):
        return None
    out = r.stdout.strip() if r.returncode == 0 else ""
    return Path(out) if out else None


def _names_commands(root: Path) -> bool:
    """Whether a config file of the repo itself (included ones and config.worktree count) names a
    command git would run. True as well when git can't say."""
    r = _git(root, "config", "--show-scope", "--get-regexp", _COMMAND_KEYS, text=False)
    if r.returncode not in (0, 1):  # 1: no such key
        return True
    return any(line.startswith((b"local\t", b"worktree\t")) for line in r.stdout.splitlines())


def dirty_paths(root: Path) -> dict[str, str]:
    """Map repo-relative path -> porcelain status for every changed/untracked file, new folders
    opened up to their files. Empty when the repo's own config names commands git would run
    (see module docstring)."""
    try:
        if _names_commands(root):
            return {}
        r = _git(
            root, "status", "--porcelain", "-z", "--untracked-files=all",
            "--ignore-submodules=all", text=False,
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    if r.returncode != 0:
        return {}
    out: dict[str, str] = {}
    entries = iter(r.stdout.decode("utf-8", "replace").split("\0"))
    for entry in entries:
        if len(entry) < 4:
            continue
        code, path = entry[:2], entry[3:]
        if "R" in code or "C" in code:
            next(entries, None)  # the old path follows; the new one is what exists now
        out[path] = code
    return out


def head_snapshots(root: Path, relpaths: list[str]) -> dict[str, Snapshot]:
    """The committed (HEAD) content of each path, within the limits ``read_snapshots`` has;
    ``None`` if it isn't tracked there."""
    out: dict[str, Snapshot] = dict.fromkeys(relpaths)
    if not out:
        return out
    try:
        tree = _git(root, "ls-tree", "-r", "-z", "HEAD", text=False).stdout.decode("utf-8", "replace")
        blobs = {}
        for entry in tree.split("\0"):
            info, _, path = entry.partition("\t")
            if path in out and info.split()[1] == "blob":
                blobs[path] = info.split()[2]
        sizes = _git(
            root, "cat-file", "--batch-check", input="".join(f"{b}\n" for b in blobs.values())
        ).stdout.splitlines()
        wanted = {}
        room = diff.MAX_TURN_COPY
        for (path, blob), answer in zip(blobs.items(), sizes, strict=False):
            _, kind, *size = answer.split()  # "<id> blob <size>" or "<id> missing"
            if kind != "blob":
                continue
            if int(size[0]) > min(room, diff.MAX_TEXT_COPY):
                out[path] = Unread(int(size[0]), 0, "too large")
            else:
                wanted[path] = blob
                room -= int(size[0])
        with (
            subprocess.Popen(
                [*_GIT, "-C", str(root), "cat-file", "--batch"], env=_env(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            ) as git,
            selectors.DefaultSelector() as answered,
        ):
            answered.register(git.stdout, selectors.EVENT_READ)
            for path, blob in wanted.items():
                git.stdin.write(f"{blob}\n".encode())
                git.stdin.flush()
                if not answered.select(_TIMEOUT):
                    git.kill()
                    break
                out[path] = git.stdout.read(int(git.stdout.readline().split()[2]))
                git.stdout.read(1)
    except (OSError, subprocess.SubprocessError):
        pass
    return out

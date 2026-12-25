"""git-based discovery of shell-touched files for the turn diff (Spring 2 P3)."""

from __future__ import annotations

import subprocess

from assistant.agent import diff
from assistant.agent.git_changes import dirty_paths, head_bytes, repo_root
from assistant.agent.session import Session
from tests.test_agent_loop import FakeLLM, _collect, _loop


def _init_repo(d):
    subprocess.run(["git", "init", "-q", str(d)], check=True)
    subprocess.run(["git", "-C", str(d), "config", "user.email", "t@t"], check=True)
    subprocess.run(["git", "-C", str(d), "config", "user.name", "t"], check=True)
    (d / "a.txt").write_text("hello\n")
    subprocess.run(["git", "-C", str(d), "add", "."], check=True)
    subprocess.run(["git", "-C", str(d), "commit", "-qm", "init"], check=True)


def test_repo_root_is_none_outside_a_repo(tmp_path):
    assert repo_root(tmp_path) is None


def test_dirty_paths_lists_modified_and_untracked(tmp_path):
    _init_repo(tmp_path)
    root = repo_root(tmp_path)
    assert root is not None
    (tmp_path / "a.txt").write_text("changed\n")
    (tmp_path / "b.txt").write_text("new\n")
    dirty = dirty_paths(root)
    assert "a.txt" in dirty and "b.txt" in dirty


def test_head_bytes_returns_committed_or_none(tmp_path):
    _init_repo(tmp_path)
    root = repo_root(tmp_path)
    assert head_bytes(root, "a.txt") == b"hello\n"  # committed content
    assert head_bytes(root, "never.txt") is None  # not tracked


async def _shell_turn(repo, command):
    """The turn_diff of a turn whose only tool call is `command`, or None."""
    llm = FakeLLM([
        [{"type": "tool_calls", "tool_calls": [
            {"id": "c1", "name": "bash", "arguments": {"command": command}}]}],
        [{"type": "text", "content": "done"}],
    ])
    loop = _loop(llm, repo, approval_required=False)
    events = await _collect(loop.run(Session(id="sh"), "go", "m"))
    return next((e for e in events if e["type"] == "turn_diff"), None)


async def test_fb20261225b_shell_changes_list_non_ascii_names_and_files_in_new_folders(tmp_path):
    # "中文檔名和新資料夾裡的檔案，不會出現在該輪的變更清單": git quotes the first and folds the
    # second into "folder/", so neither path could be read and both were dropped silently.
    repo = tmp_path.resolve()
    _init_repo(repo)
    (repo / "報告.txt").write_text("舊\n")
    (repo / "my notes.txt").write_text("old\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "more"], check=True)
    event = await _shell_turn(repo, (
        "echo 新 > 報告.txt; echo new > 'my notes.txt'; echo x > 'a -> b.txt'; "
        "mkdir -p 資料/子; echo 1 > 資料/子/一.txt; git mv a.txt moved.txt"
    ))
    assert event is not None
    assert {f["path"]: f["status"] for f in event["files"]} == {
        "報告.txt": "modified",
        "my notes.txt": "modified",
        "a -> b.txt": "added",
        "資料/子/一.txt": "added",
        "moved.txt": "added",
    }
    assert "-舊" in event["diff"] and "+新" in event["diff"]


async def test_untouched_files_in_an_untracked_folder_are_not_called_changes(tmp_path):
    repo = tmp_path.resolve()
    _init_repo(repo)
    (repo / "data").mkdir()
    (repo / "data" / "old.txt").write_text("old\n")
    event = await _shell_turn(repo, "echo new > data/new.txt")
    assert event is not None
    assert [f["path"] for f in event["files"]] == ["data/new.txt"]


async def test_a_big_untracked_folder_is_compared_without_holding_it_in_memory(
    tmp_path, monkeypatch
):
    # Now that new folders are opened up, a folder of downloads must not be copied into memory
    # on every turn, and running out of room must not turn untouched files into changes.
    monkeypatch.setattr(diff, "_MAX_TURN_COPY", 1000)
    repo = tmp_path.resolve()
    _init_repo(repo)
    (repo / "data").mkdir()
    for i in range(10):
        (repo / "data" / f"{i}.txt").write_text(str(i) * 400)
    event = await _shell_turn(repo, "echo more >> data/9.txt; seq 400 > data/00.txt")
    assert event is not None
    assert {f["path"]: f["status"] for f in event["files"]} == {
        "data/00.txt": "added", "data/9.txt": "modified",
    }

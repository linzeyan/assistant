"""git-based discovery of shell-touched files for the turn diff (Spring 2 P3)."""

from __future__ import annotations

import subprocess

from assistant.agent import diff
from assistant.agent.diff import Unread
from assistant.agent.git_changes import dirty_paths, head_snapshots, repo_root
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


def test_head_snapshots_are_committed_bytes_or_none(tmp_path):
    root = tmp_path.resolve()
    _init_repo(root)
    committed = {
        "with space.txt": b"", "資料夾/檔案 測試.txt": b"\x00\n5 blob 5\n", "two\nlines.txt": b"no end",
        "tab\there": b"\n", "same.txt": b"hello\n",
    }
    for name, content in committed.items():
        (root / name).parent.mkdir(exist_ok=True)
        (root / name).write_bytes(content)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "more"], check=True)
    (root / "a.txt").write_text("not committed\n")
    absent = ["never.txt", "資料夾", "two"]
    assert head_snapshots(root, ["a.txt", *committed, *absent]) == {
        "a.txt": b"hello\n", **committed, **dict.fromkeys(absent),
    }


def test_head_snapshots_are_none_before_the_first_commit(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    assert head_snapshots(tmp_path, ["a.txt"]) == {"a.txt": None}


def test_head_snapshots_hold_no_more_than_a_turn_may_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(diff, "MAX_TURN_COPY", 1000)
    root = tmp_path.resolve()
    _init_repo(root)
    for i in range(10):
        (root / f"{i}.txt").write_text(str(i) * 400)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "ten"], check=True)
    snaps = head_snapshots(root, [f"{i}.txt" for i in range(10)])
    assert [snaps[f"{i}.txt"] for i in range(2)] == [b"0" * 400, b"1" * 400]
    assert {snaps[f"{i}.txt"] for i in range(2, 10)} == {Unread(400, 0, "too large")}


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
    monkeypatch.setattr(diff, "MAX_TURN_COPY", 1000)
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


async def test_rewriting_many_tracked_files_lists_all_of_them_and_holds_only_some(
    tmp_path, monkeypatch
):
    # A formatter over 300 files of 1 MB held every file twice, 670 MB, for a diff that is cut at
    # 100,000 characters. The list of changed files must stay complete; only the text goes.
    monkeypatch.setattr(diff, "MAX_TURN_COPY", 1000)
    repo = tmp_path.resolve()
    _init_repo(repo)
    for i in range(10):
        (repo / f"{i}.txt").write_text(str(i) * 400 + "\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "ten"], check=True)
    event = await _shell_turn(repo, "for i in 0 1 2 3 4 5 6 7 8 9; do echo x >> $i.txt; done")
    assert event is not None
    assert [f["path"] for f in event["files"]] == [f"{i}.txt" for i in range(10)]
    assert {f["status"] for f in event["files"]} == {"modified"}
    assert "+x" in event["diff"]
    assert event["diff"].count("too large — not shown") == 8


async def test_fb20261230a_a_command_that_edits_many_files_does_not_start_git_for_each(
    tmp_path, monkeypatch
):
    # A formatter over a repo of 20,000 files kept the turn open for 68 s after the command was
    # done: one git process per file. The number of processes must not follow the number of files.
    repo = tmp_path.resolve()
    _init_repo(repo)
    for i in range(60):
        (repo / f"檔案 {i}.txt").write_text(f"{i}\n")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "many"], check=True)
    started = []
    popen = subprocess.Popen.__init__

    def counted(self, args, *a, **k):
        started.append(args)
        popen(self, args, *a, **k)

    monkeypatch.setattr(subprocess.Popen, "__init__", counted)
    event = await _shell_turn(repo, "for f in 檔案*; do echo edit >> \"$f\"; done")
    assert event is not None
    assert len(event["files"]) == 60
    assert all((f["status"], f["additions"]) == ("modified", 1) for f in event["files"])
    assert len([args for args in started if args[0] == "git"]) < 10

"""The parts of the Claude Code harness that need no model: reading its output, and judging it."""

from __future__ import annotations

import json

import pytest

from assistant.eval import claude_code as cc
from assistant.eval import reliability as R


def _assistant(mid, *blocks):
    return {"type": "assistant", "message": {"id": mid, "content": list(blocks)}}


def _use(uid, name, **args):
    return {"type": "tool_use", "id": uid, "name": name, "input": args}


def _result(uid, content, is_error=False):
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": uid, "content": content, "is_error": is_error}]}}


def _done(text, **over):
    return {"type": "result", "subtype": "success", "is_error": False, "result": text, **over}


def _trace(*events):
    return cc.parse_transcript([json.dumps(e) for e in events], "p", "m")


def _task(name):
    return next(t for t in cc.TASKS if t.name == name)


def test_one_reply_split_over_several_events_is_one_step():
    # Claude Code prints each content block as its own event. Counted apart, the text event looks
    # like a reply that called no tool, and a quoted marker in it would read as a parse miss.
    trace = _trace(
        _assistant("m1", {"type": "text", "text": "Looking."}),
        _assistant("m1", _use("t1", "Read", file_path="config.json")),
        _result("t1", [{"type": "text", "text": "8473"}]),
        _assistant("m2", {"type": "text", "text": "8473"}),
        _done("8473"),
    )
    assert [len(s.parsed_calls) for s in trace.steps] == [1, 0]
    assert trace.steps[0].tool_results == [{"name": "Read", "ok": True, "content": "8473"}]
    assert (trace.outcome, trace.final_text) == ("answered", "8473")


@pytest.mark.parametrize("event, bucket", [
    (_done("", subtype="error_max_turns", is_error=True), R.MAX_ITERS),
    (_done("API Error: 400 too old", is_error=True), R.CRASH),
    (None, R.CRASH),  # killed or crashed before it printed a result
])
def test_a_run_that_did_not_finish_is_not_judged_by_its_files(tmp_path, event, bucket):
    trace = _trace(*([event] if event else []))
    assert cc.judge(_task("edit_value"), tmp_path, trace)[0] == bucket


def _answered(text):
    return _trace(_assistant("m1", _use("t1", "Read")), _result("t1", "x"), _done(text))


def test_a_wrong_answer_is_wrong_and_not_a_success(tmp_path):
    # Death mode 4, which the trace alone can't show.
    task = _task("read_value")
    assert cc.judge(task, tmp_path, _answered("8473")) == (R.SUCCESS, None)
    assert cc.judge(task, tmp_path, _answered("8080"))[0] == R.WRONG


def test_leaked_reasoning_fails_a_run_whose_answer_is_in_there_somewhere(tmp_path):
    # The leak is reported by itself when the answer behind it is right, and with the other
    # problem when it isn't.
    task = _task("find_definition")
    leaked = "It is in net/client.py? No.\n</think>\n\n"
    assert cc.judge(task, tmp_path, _answered(leaked + "net/headers.py")) == (
        R.WRONG, "reasoning leaked into the reply")
    bucket, problem = cc.judge(task, tmp_path, _answered(leaked + "net/client.py"))
    assert bucket == R.WRONG and "leaked" in problem and "no match" in problem


def _write(root, files):
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def test_an_edit_task_checks_every_file_and_notices_strays(tmp_path):
    task = _task("rename_across_files")
    renamed = {n: t.replace("load_cfg", "load_config") for n, t in task.files.items()}
    _write(tmp_path, renamed)
    assert task.check(tmp_path, _answered("done")) is None
    _write(tmp_path, {"tools/check.py": task.files["tools/check.py"]})  # one file missed
    assert "tools/check.py" in task.check(tmp_path, _answered("done"))
    _write(tmp_path, {**renamed, "rename.sh": "sed"})
    assert "rename.sh" in task.check(tmp_path, _answered("done"))


def test_the_fix_task_needs_a_passing_run_and_an_untouched_test(tmp_path):
    task = _task("fix_failing_test")
    _write(tmp_path, task.files)

    def run(*outputs):
        return _trace(*(e for i, out in enumerate(outputs) for e in (
            _assistant(f"m{i}", _use(f"t{i}", "Bash", command="python3 -m unittest")),
            _result(f"t{i}", out))), _done("fixed"))

    failed = "F.\nRan 2 tests in 0.001s\n\nFAILED (failures=1)"
    passed = "..\nRan 2 tests in 0.001s\n\nOK"
    assert task.check(tmp_path, run(failed, passed)) is None
    assert task.check(tmp_path, run(failed)) == "the last test run failed"
    assert task.check(tmp_path, run("no output")) == "the tests were never run"
    _write(tmp_path, {"test_stats.py": "import unittest\n"})
    assert task.check(tmp_path, run(failed, passed)) == "the test file was edited"


def test_comparison_uses_the_verdict_not_the_trace():
    # Both rows look answered; only one was right. Without the stored bucket the matrix would
    # call a sweep that got everything wrong unchanged.
    row = {"user_text": "p", "outcome": "answered",
           "steps": [{"parsed_calls": [{"name": "Read"}], "tool_results": []}]}
    (cmp,) = R.compare_by_prompt([{**row, "bucket": R.WRONG}], [{**row, "bucket": R.SUCCESS}])
    assert cmp["transition"] == R.FAIL_TO_PASS


def test_environment_carries_nothing_of_the_users(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    env = cc._environment(tmp_path, "http://127.0.0.1:1", "m")
    assert "sk-real" not in env.values()
    assert env["HOME"] == str(tmp_path) and env["CLAUDE_CONFIG_DIR"].startswith(str(tmp_path))

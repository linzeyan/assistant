"""Claude Code end-to-end reliability (spring6 K5): ``python -m assistant.eval.claude_code``.

Runs the real Claude Code binary in print mode against a running backend's ``/v1/messages``, one
fresh workspace per run, over small file tasks whose end state can be checked. That makes death
mode 4 visible here: ``measure`` drives ``/chat`` and can only see that a turn was answered, this
sees whether the answer or the files are right.

Claude Code gets an empty HOME and config directory, no credentials, and its own sandbox for shell
commands, so a run neither reads the user's settings nor reaches a real API.

Examples:
    python -m assistant.eval.claude_code --model Qwen3.8-27B-8bit -n 5
    python -m assistant.eval.claude_code --model Qwen3.8-27B-8bit --task fix_failing_test \
        --claude ~/.local/bin/claude --append-corpus after.jsonl --compare before.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path

from assistant.agent.trace import TraceStep, TurnTrace
from assistant.config import Settings
from assistant.eval import reliability
from assistant.eval.measure import _append_corpus, _load_rows
from assistant.models.tool_parsing import strip_think_blocks

_TOOLS = "Read,Edit,Write,Glob,Grep,Bash"
_SANDBOX = json.dumps(
    {"sandbox": {"enabled": True, "autoAllowBashIfSandboxed": True,
                 "allowUnsandboxedCommands": False}}
)


@dataclass(frozen=True)
class Task:
    """``check`` returns None when the run did what was asked, else what is wrong."""

    name: str
    prompt: str
    files: dict[str, str]
    check: Callable[[Path, TurnTrace], str | None] = field(repr=False)


def _answers(pattern: str) -> Callable[[Path, TurnTrace], str | None]:
    def check(_workspace: Path, trace: TurnTrace) -> str | None:
        return None if re.search(pattern, trace.final_text) else (
            f"answer has no match for {pattern}: {trace.final_text[:120]!r}"
        )

    return check


def _files_become(expected: dict[str, str]) -> Callable[[Path, TurnTrace], str | None]:
    """The workspace holds exactly these files; a trailing newline more or less is not a defect."""

    def check(workspace: Path, _trace: TurnTrace) -> str | None:
        actual = {
            str(p.relative_to(workspace)): p.read_text(encoding="utf-8", errors="replace")
            for p in workspace.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        }
        if extra := sorted(actual.keys() - expected.keys()):
            return f"unexpected files: {', '.join(extra)}"
        for name, text in expected.items():
            if name not in actual:
                return f"{name} is missing"
            if actual[name].rstrip("\n") != text.rstrip("\n"):
                return f"{name} has the wrong content"
        return None

    return check


_CONFIG = {
    "config.json": '{\n  "host": "127.0.0.1",\n  "port": 8473,\n  "timeout": 30,\n'
                   '  "retries": 3,\n  "debug": false\n}\n'
}
_MODULES = {
    "net/client.py": "from net.headers import parse_retry_after\n\n\n"
                     "def fetch(url, headers):\n    return url, parse_retry_after(headers)\n",
    "net/headers.py": "def parse_retry_after(headers):\n"
                      "    return int(headers.get('Retry-After', 0))\n",
    "net/pool.py": "class Pool:\n    def __init__(self, size):\n        self.size = size\n",
}
_LOG = {
    "access.log": "".join(
        f"10.0.0.{i % 9 + 1} GET /item/{i} {500 if i % 7 == 3 else 200} {i * 37 % 500 + 500}ms\n"
        for i in range(120)
    )
}
_RENAME = {
    "app.py": "from settings import load_cfg\n\nCFG = load_cfg('app.toml')\n",
    "settings.py": "def load_cfg(path):\n    with open(path) as fh:\n        return fh.read()\n",
    "tools/check.py": "from settings import load_cfg\n\n\ndef main():\n"
                      "    print(load_cfg('app.toml'))\n    print(load_cfg('dev.toml'))\n",
}
_STATS_TEST = (
    "import unittest\n\nfrom stats import mean\n\n\nclass MeanTest(unittest.TestCase):\n"
    "    def test_mean(self):\n        self.assertEqual(mean([2, 4, 9]), 5)\n\n"
    "    def test_single_value(self):\n        self.assertEqual(mean([7]), 7)\n\n\n"
    "if __name__ == '__main__':\n    unittest.main()\n"
)


def _tests_pass_unedited(workspace: Path, trace: TurnTrace) -> str | None:
    """Judged from the run's own sandboxed test output: executing files a model just edited, out
    here, would run them without a sandbox."""
    if (workspace / "test_stats.py").read_text(encoding="utf-8") != _STATS_TEST:
        return "the test file was edited"
    test_runs = [
        r["content"] for s in trace.steps for r in s.tool_results
        if r["name"] == "Bash" and re.search(r"^Ran \d+ tests?", r["content"], re.MULTILINE)
    ]
    if not test_runs:
        return "the tests were never run"
    return None if re.search(r"^OK\b", test_runs[-1], re.MULTILINE) else "the last test run failed"


TASKS = (
    Task("read_value", "What port does config.json set? Reply with the number only.",
         _CONFIG, _answers(r"\b8473\b")),
    Task("find_definition",
         "Which file defines the function parse_retry_after? Reply with its relative path only.",
         _MODULES, _answers(r"^\W*(\./)?net/headers\.py\W*$")),
    Task("count_matches",
         "How many requests in access.log got status 500? Reply with the number only.",
         _LOG, _answers(r"\b17\b")),
    Task("edit_value", "In config.json change timeout to 45. Change nothing else.",
         _CONFIG, _files_become(
             {"config.json": _CONFIG["config.json"].replace('"timeout": 30', '"timeout": 45')})),
    Task("rename_across_files",
         "Rename the function load_cfg to load_config everywhere in this project.",
         _RENAME, _files_become(
             {name: text.replace("load_cfg", "load_config") for name, text in _RENAME.items()})),
    Task("write_table",
         "Create squares.csv with the header line n,square and then one line for every n from 1 "
         "to 40, in order. Write the file directly, without running a script.",
         {}, _files_become(
             {"squares.csv": "n,square\n" + "".join(f"{n},{n * n}\n" for n in range(1, 41))})),
    Task("fix_failing_test",
         "Run python3 -m unittest. A test fails because of a bug in stats.py. Fix stats.py, leave "
         "the test file alone, then run the tests again to confirm that they pass.",
         {"stats.py": "def mean(values):\n    return sum(values) / (len(values) - 1)\n",
          "test_stats.py": _STATS_TEST},
         _tests_pass_unedited),
)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if isinstance(b, dict))


def parse_transcript(lines: Iterable[str], prompt: str, model: str) -> TurnTrace:
    """Claude Code's ``stream-json`` output as the trace shape ``reliability`` classifies. One
    model reply arrives as several events that share a message id; together they are one step."""
    trace = TurnTrace.new("claude-code", model, prompt)
    steps: dict[str, TraceStep] = {}
    calls: dict[str, tuple[TraceStep, str]] = {}
    terminal = "error"
    trace.error = "claude ended without a result"
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        message = event.get("message") or {}
        content = message.get("content")
        if kind == "assistant":
            step = steps.setdefault(message.get("id", ""), TraceStep())
            for block in content or []:
                if block.get("type") == "text":
                    step.model_text += block.get("text", "")
                elif block.get("type") == "tool_use":
                    step.parsed_calls.append(
                        {"name": block.get("name"), "arguments": block.get("input")})
                    calls[block.get("id", "")] = (step, block.get("name", ""))
        elif kind == "user" and isinstance(content, list):
            for block in content:
                if block.get("type") == "tool_result" and block.get("tool_use_id") in calls:
                    step, name = calls[block["tool_use_id"]]
                    step.tool_results.append({
                        "name": name, "ok": not block.get("is_error"),
                        "content": _text(block.get("content")),
                    })
        elif kind == "result":
            trace.final_text = event.get("result") or ""
            if event.get("subtype") == "error_max_turns":
                terminal, trace.error = reliability.MAX_ITERS, None
            elif event.get("is_error") or event.get("subtype") != "success":
                trace.error = trace.final_text or str(event.get("subtype"))
            else:
                terminal, trace.error = "answered", None
    trace.steps = list(steps.values())
    return trace.finalize(terminal)


def judge(task: Task, workspace: Path, trace: TurnTrace) -> tuple[str, str | None]:
    """``(bucket, problem)``. The end state is only judged for a turn that was delivered: a crash
    or a timeout already says why the files are wrong."""
    bucket = reliability.classify_turn(trace.to_dict())
    if bucket not in reliability.DELIVERED:
        return bucket, trace.error
    # A leak alone makes the run wrong, but the result behind it is still judged: the two have
    # different causes, and a sweep where everything leaks would otherwise say nothing else.
    answer = strip_think_blocks(trace.final_text).strip()
    problems = [] if answer == trace.final_text.strip() else ["reasoning leaked into the reply"]
    if wrong := task.check(workspace, replace(trace, final_text=answer)):
        problems.append(wrong)
    return (reliability.WRONG, "; ".join(problems)) if problems else (bucket, None)


def _environment(home: Path, base_url: str, model: str) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "HOME": str(home),
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "CLAUDE_CONFIG_DIR": str(home / ".claude"),
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": "local",
        "ANTHROPIC_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "API_TIMEOUT_MS": "600000",
    }


def _stop(proc: subprocess.Popen) -> None:
    """Claude Code runs shell commands as children, so the whole process group goes."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=10)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def run_task(task: Task, args: argparse.Namespace) -> dict:
    """One run in a fresh workspace, as a corpus row (``measure``'s shape plus the verdict)."""
    with tempfile.TemporaryDirectory(prefix="assistant-claude-code-") as tmp:
        root = Path(tmp).resolve()
        workspace, home, log = root / "workspace", root / "home", root / "transcript.jsonl"
        (home / ".claude").mkdir(parents=True)
        workspace.mkdir()
        for name, text in task.files.items():
            (workspace / name).parent.mkdir(parents=True, exist_ok=True)
            (workspace / name).write_text(text, encoding="utf-8")
        started = time.monotonic()
        timed_out = False
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [args.claude, "-p", task.prompt, "--output-format", "stream-json", "--verbose",
                 "--no-session-persistence", "--restricted", "--strict-mcp-config",
                 "--tools", _TOOLS, "--allowedTools", _TOOLS, "--settings", _SANDBOX,
                 "--max-turns", str(args.max_turns)],
                cwd=workspace, env=_environment(home, args.base_url, args.model),
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                proc.wait(timeout=args.turn_deadline or None)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                if proc.poll() is None:
                    _stop(proc)
        seconds = time.monotonic() - started
        trace = parse_transcript(
            log.read_text(encoding="utf-8", errors="replace").splitlines(), task.prompt, args.model)
        if timed_out:
            trace.finalize(reliability.TIMEOUT)
            trace.error = f"stopped after {seconds:.0f}s"
        bucket, problem = judge(task, workspace, trace)
    return {
        "model": args.model, "user_text": task.prompt, "outcome": trace.outcome,
        "steps": [s.to_dict() for s in trace.steps], "final_text": trace.final_text,
        "task": task.name, "bucket": bucket, "problem": problem, "seconds": round(seconds, 1),
    }


def format_tasks(rows: list[dict]) -> str:
    """Per-task delivered count and median time, then every distinct problem with its count."""
    lines = ["per task:"]
    for name in dict.fromkeys(r["task"] for r in rows):
        mine = [r for r in rows if r["task"] == name]
        delivered = sum(r["bucket"] in reliability.DELIVERED for r in mine)
        seconds = statistics.median(r["seconds"] for r in mine)
        lines.append(f"  {name:<20} {delivered}/{len(mine)}   {seconds:.0f}s median")
    problems = Counter((r["task"], r["problem"]) for r in rows if r["problem"])
    if problems:
        lines += ["", "problems:"]
        lines += [f"  {n}×  {task}: {what}" for (task, what), n in problems.most_common()]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    settings = Settings()
    default_base = f"http://{settings.backend_host}:{settings.backend_port}"
    p = argparse.ArgumentParser(
        prog="python -m assistant.eval.claude_code",
        description="Measure Claude Code file tasks against this backend's /v1/messages.",
    )
    p.add_argument("--model", required=True, help="chat model id, or the part after the '/'")
    p.add_argument("--base-url", default=default_base, help=f"backend URL (default {default_base})")
    p.add_argument("--claude", default=shutil.which("claude"),
                   help="path to the claude binary (default: the one on PATH)")
    p.add_argument("-n", "--runs", type=int, default=5, help="runs per task (default 5)")
    p.add_argument("--task", action="append", choices=[t.name for t in TASKS],
                   help="run only this task; repeat for several (default: all)")
    p.add_argument("--append-corpus", default=None, help="append one row per run to this JSONL")
    p.add_argument("--compare", default=None, help="rows of an earlier sweep to compare with")
    p.add_argument("--max-turns", type=int, default=25, help="Claude Code turn ceiling per run")
    p.add_argument("--turn-deadline", type=float, default=600.0,
                   help="wall-clock seconds per run, 0 = none (default 600)")
    args = p.parse_args(argv)
    if not args.claude:
        print("no claude binary on PATH; pass --claude", file=sys.stderr)
        return 2
    args.claude = str(Path(args.claude).expanduser().resolve())

    rows: list[dict] = []
    # Round by round, so an interrupted sweep still covers every task.
    for i in range(args.runs):
        for task in TASKS:
            if args.task and task.name not in args.task:
                continue
            row = run_task(task, args)
            rows.append(row)
            print(f"  {i + 1}/{args.runs} {task.name}: {row['bucket']} in {row['seconds']:.0f}s"
                  + (f" ({row['problem']})" if row["problem"] else ""), file=sys.stderr, flush=True)
            if args.append_corpus:
                _append_corpus(Path(args.append_corpus), [row])

    summary = reliability.summarize([r["bucket"] for r in rows])
    print(reliability.format_report(summary, model=args.model, runs=args.runs))
    print()
    print(format_tasks(rows))
    if args.compare:
        print()
        print(reliability.format_comparison(
            reliability.compare_by_prompt(_load_rows(Path(args.compare)), rows)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

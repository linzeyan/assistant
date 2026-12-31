"""Wildcard permission rules (S5): allow/deny/ask over (tool, resource), deny first and
then the last match, plus ask-once-per-session. These encode WHY — a pre-authorised safe tool must not prompt, a
denied dangerous one must not run, and an already-granted action must not nag again."""

import pytest

from assistant.agent.loop import AgentLoop
from assistant.tools.approval import Rule, resource_of
from assistant.tools.base import Tool, ToolResult


_PROPS = {k: {"type": "string"} for k in ("path", "command", "url", "pattern", "name")}
_SCOPE = ("session", "/work")


def _tool(name: str, needs_approval: bool = True, props: dict = _PROPS) -> Tool:
    async def handler(args, ctx):
        return ToolResult(True, "ok")

    return Tool(name=name, description="",
                parameters={"type": "object", "properties": props},
                handler=handler, needs_approval=needs_approval)


def _loop(rules=None, ask_once: bool = True) -> AgentLoop:
    # _rule_decision/_remember touch only rule state, so the other deps can be None.
    return AgentLoop(None, None, None, None, approval_rules=rules, approval_ask_once=ask_once)


class _FakeRegistry:
    # Mirrors ToolRegistry.all(): _visible_tool_schemas iterates Tools (for check_fn/blanket-deny),
    # not pre-built schema dicts. These tools have no check_fn, so the schema gate is a no-op here.
    def __init__(self, names):
        self._tools = [_tool(n) for n in names]

    def all(self):
        return self._tools


def _loop_with_tools(names, rules=None) -> AgentLoop:
    return AgentLoop(None, _FakeRegistry(names), None, None, approval_rules=rules)


def _visible_names(loop) -> list[str]:
    # ctx=None is fine: these tools have no check_fn, so the context is never consulted.
    return [s["function"]["name"] for s in (loop._visible_tool_schemas(None) or [])]


# --- Rule parsing / matching ---
def test_rule_from_dict_rejects_bad_decision():
    with pytest.raises(ValueError):
        Rule.from_dict({"action": "bash", "decision": "maybe"})


def test_rule_from_dict_requires_action():
    with pytest.raises(ValueError):
        Rule.from_dict({"decision": "allow"})


def test_rule_matches_action_and_resource_globs():
    r = Rule(action="write_*", resource="src/*", decision="deny")
    assert r.matches("write_file", "src/main.py")
    assert not r.matches("read_file", "src/main.py")  # action glob misses
    assert not r.matches("write_file", "docs/readme.md")  # resource glob misses


def test_resource_of_precedence_and_empty():
    tool = _tool("t")
    assert resource_of(tool, {"path": "a", "command": "b"}) == "a"  # path beats command
    assert resource_of(tool, {"command": "ls"}) == "ls"
    assert resource_of(tool, {}) == ""


def test_resource_of_ignores_keys_the_tool_does_not_declare():
    # The model writes the arguments: an undeclared "path" on bash must not become the resource
    # a rule is matched against while the handler runs "command".
    bash = _tool("bash", props={"command": {"type": "string"}})
    assert resource_of(bash, {"path": "ls", "command": "rm -rf x"}) == "rm -rf x"


# --- loop decision ---
def test_safe_tool_always_allows():
    assert _loop()._rule_decision(_tool("read_file", needs_approval=False), {}, _SCOPE) == "allow"


def test_allow_rule_skips_prompt():
    loop = _loop([Rule("bash", "*", "allow")])
    assert loop._rule_decision(_tool("bash"), {"command": "ls"}, _SCOPE) == "allow"


def test_deny_rule_refuses():
    loop = _loop([Rule("bash", "rm *", "deny")])
    assert loop._rule_decision(_tool("bash"), {"command": "rm -rf x"}, _SCOPE) == "deny"


def test_no_rule_falls_through_to_ask():
    assert _loop()._rule_decision(_tool("bash"), {"command": "ls"}, _SCOPE) == "ask"


def test_deny_wins_regardless_of_position():
    # deny-priority: even with allow listed last, a matching deny must win (fail safe).
    loop = _loop([Rule("bash", "rm *", "deny"), Rule("bash", "rm *", "allow")])
    assert loop._rule_decision(_tool("bash"), {"command": "rm x"}, _SCOPE) == "deny"


def test_last_match_wins_among_non_deny():
    loop = _loop([Rule("bash", "*", "allow"), Rule("bash", "make *", "ask")])
    assert loop._rule_decision(_tool("bash"), {"command": "make test"}, _SCOPE) == "ask"  # last match
    assert loop._rule_decision(_tool("bash"), {"command": "ls"}, _SCOPE) == "allow"  # only the first


@pytest.mark.parametrize("more", [
    "; touch x", " && touch x", " | sh", " &", "\ntouch x", " `touch x`", " $(touch x)",
    " < in", " > out",
])
def test_fb20261231e_an_allow_rule_with_a_wildcard_covers_one_command_only(more):
    # "make *" reads as "make may run"; the * also took in whatever the model put after it.
    bash, command = _tool("bash"), f"make test{more}"

    def decide(*rules):
        return _loop(list(rules))._rule_decision(bash, {"command": command}, _SCOPE)

    assert decide(Rule("bash", "make *", "allow")) == "ask"
    assert decide(Rule("*", "mak[e] *", "allow")) == "ask"
    # Rules that say this much on purpose, whichever side of the narrow one they are on.
    for wide in (Rule("bash", "*", "allow"), Rule("bash", command, "allow")):
        assert decide(wide) == "allow"
        assert decide(wide, Rule("bash", "make *", "allow")) == "allow"
    # A rule that holds the model back still reads the whole line.
    assert decide(Rule("bash", "*", "allow"), Rule("bash", "make *", "ask")) == "ask"
    assert decide(Rule("bash", "*", "allow"), Rule("bash", "make *", "deny")) == "deny"


def test_a_wildcard_allow_rule_still_covers_a_plain_command():
    loop = _loop([Rule("bash", "make *", "allow"), Rule("write_file", "/work/*", "allow")])
    plain = {"command": "make test CC=clang $HOME"}
    assert loop._rule_decision(_tool("bash"), plain, _SCOPE) == "allow"
    odd_name = {"path": "/work/a;b & c.txt"}
    assert loop._rule_decision(_tool("write_file"), odd_name, _SCOPE) == "allow"


def test_ask_once_remembers_exact_resource_only():
    loop = _loop()  # no rules -> default ask
    tool, args = _tool("bash"), {"command": "make test"}
    assert loop._rule_decision(tool, args, _SCOPE) == "ask"
    loop._remember(tool, args, _SCOPE)
    assert loop._rule_decision(tool, args, _SCOPE) == "allow"  # same command -> no re-prompt
    assert loop._rule_decision(tool, {"command": "make build"}, _SCOPE) == "ask"  # different -> ask
    assert loop._rule_decision(tool, args, ("other", "/work")) == "ask"  # other conversation
    assert loop._rule_decision(tool, args, ("session", "/elsewhere")) == "ask"  # other directory


def test_deny_rule_binds_a_tool_that_needs_no_approval():
    loop = _loop([Rule("read_file", "*/.ssh/*", "deny")])
    read = _tool("read_file", needs_approval=False)
    assert loop._rule_decision(read, {"path": "/u/.ssh/id_rsa"}, _SCOPE) == "deny"
    assert loop._rule_decision(read, {"path": "/u/notes.txt"}, _SCOPE) == "allow"


def test_ask_rule_binds_a_tool_that_needs_no_approval():
    loop = _loop([Rule("fetch_url", "*", "ask"), Rule("fetch_url", "https://docs.*", "allow")])
    fetch = _tool("fetch_url", needs_approval=False)
    assert loop._rule_decision(fetch, {"url": "https://a.example"}, _SCOPE) == "ask"
    assert loop._rule_decision(fetch, {"url": "https://docs.example"}, _SCOPE) == "allow"
    assert loop._rule_decision(_tool("glob", False), {"pattern": "*"}, _SCOPE) == "allow"


def test_ask_once_disabled_never_remembers():
    loop = _loop(ask_once=False)
    tool, args = _tool("bash"), {"command": "make test"}
    loop._remember(tool, args, _SCOPE)
    assert loop._rule_decision(tool, args, _SCOPE) == "ask"


# --- schema filtering (S5): blanket deny hides the tool from the model ---
def test_blanket_deny_hides_tool_from_schema():
    loop = _loop_with_tools(["bash", "read_file"], [Rule("bash", "*", "deny")])
    assert _visible_names(loop) == ["read_file"]  # bash never offered


def test_resource_specific_deny_keeps_tool_visible():
    # Denying only `rm *` doesn't make bash unusable — it stays in the schema, enforced live.
    loop = _loop_with_tools(["bash", "read_file"], [Rule("bash", "rm *", "deny")])
    assert _visible_names(loop) == ["bash", "read_file"]


def test_no_rules_shows_all_tools():
    loop = _loop_with_tools(["bash", "read_file"])
    assert _visible_names(loop) == ["bash", "read_file"]


def test_is_blanket_deny_predicate():
    assert Rule("bash", "*", "deny").is_blanket_deny("bash")
    assert Rule("*", "**", "deny").is_blanket_deny("write_file")  # wildcard action + all
    assert not Rule("bash", "rm *", "deny").is_blanket_deny("bash")  # resource-specific
    assert not Rule("bash", "*", "allow").is_blanket_deny("bash")  # not a deny

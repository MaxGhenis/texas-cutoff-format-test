"""Round-3 audit rules, on MOCK records: a retried connection does not fail a Sol turn that completes, `-c` keys
compare as the dotted paths Codex applies, a valued flag with no value counts as unknown, malformed records give
fixed-wording problems instead of raising, and a Codex launch must stream JSON."""

from __future__ import annotations

import copy
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cutoff import audit
from test_audit import FINAL, MESSAGE_ID, SANDBOX, claude_record, codex_record, drop_config, of_type, run, set_after, stream

RECONNECT = {"type": "error", "message": "Reconnecting... 1/5"}


def problems(kind, rec):
    out = run(kind, rec)
    assert out["passed"] == (not out["problems"])
    return out["problems"]


# Finding 1: Codex's reconnecting notice, a top-level error event, fails nothing; the turn check decides. Every
# other top-level error fails (tests/test_r3_unify.py).


def test_a_reconnect_notice_before_a_completed_turn_passes():
    rec = codex_record()
    rec["events"].insert(2, RECONNECT)
    assert [e["type"] for e in rec["events"]][:3] == ["thread.started", "turn.started", "error"]
    out = run("codex", rec)
    assert out["passed"] and out["problems"] == [] and out["final"] == FINAL


@pytest.mark.parametrize("at", range(6))
def test_reconnect_notices_anywhere_between_the_thread_and_the_completion_pass(at):
    """Round 8: the turn's completion must be the stream's last event, so notices after it (at 5) fail on that alone;
    and (wave 2) the thread's start must be the first, so notices before it (at 0) fail on that alone."""
    rec = codex_record()
    rec["events"][at:at] = [{"type": "error", "message": f"Reconnecting... {n}/5"} for n in (1, 2, 3)]
    out = run("codex", rec)
    expected = {0: ["stream: an event comes before the thread starts"], 5: ["stream: an event follows the turn's completion"]}.get(at, [])
    assert out["problems"] == expected and out["final"] == FINAL and out["tool_calls"] == 0


@pytest.mark.parametrize("tail, why", [
    ([RECONNECT, {"type": "turn.failed", "error": {"message": "MOCK"}}], "turns: 1 started, 0 completed, 1 failed, last turn.failed"),
    ([RECONNECT], "turns: 1 started, 0 completed, 0 failed, last turn.started"),
    ([RECONNECT, {"type": "item.completed", "item": {"type": "agent_message", "text": FINAL}}],
     "turns: 1 started, 0 completed, 0 failed, last turn.started"),
    ([RECONNECT, {"type": "turn.failed", "error": {"message": "MOCK"}},
      {"type": "item.completed", "item": {"type": "agent_message", "text": FINAL}}, {"type": "turn.completed", "usage": {}}],
     "turns: 1 started, 1 completed, 1 failed, last turn.completed"),
])  # fmt: skip
def test_an_error_with_no_completed_turn_fails_through_the_turn_check(tail, why):
    rec = codex_record()
    rec["events"] = [{"type": "thread.started", "thread_id": "MOCK"}, {"type": "turn.started"}, *tail]
    assert audit.codex_final(rec["events"])[1] == why
    assert problems("codex", rec) == [f"stream: {why}"]


def test_an_error_item_still_fails_as_an_item_beyond_messages_and_notes():
    """The reconnecting notice is an event; an error item stays under the item rule."""
    rec = codex_record()
    rec["events"].insert(3, {"type": "item.completed", "item": {"type": "error", "message": "MOCK"}})
    assert problems("codex", rec) == ["the context called tools or raised errors: 1 kind(s) of item beyond messages, "
                                      "reasoning and to-do notes"]  # fmt: skip


# Finding 2: Codex applies each `-c` key as a dotted path into one tree, in order.

OVERLAP = "configuration key(s) overlap another key's path"
REPEAT = "configuration key(s) set more than once"
ODD = "setting(s) beyond a feature switched off"
DEEPER = [f"{key}.{leaf}=false" for key in ("features.multi_agent", "features.multi_agent_v2", "features.memories")
          for leaf in ("x", "enabled")]  # fmt: skip


@pytest.mark.parametrize("extra", DEEPER)
def test_a_later_setting_under_a_required_feature_fails(extra):
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]


@pytest.mark.parametrize("extra", DEEPER)
def test_an_earlier_setting_under_a_required_feature_fails(extra):
    rec = codex_record()
    rec["launch"]["argv"][2:2] = ["-c", extra]
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]


@pytest.mark.parametrize("extra", ["project_doc_max_bytes.x=0", 'web_search.mode="disabled"', "model_reasoning_effort.x=ultra",
                                   "features={multi_agent=true}", 'history.persistence.x="none"',
                                   "shell_environment_policy=false"])  # fmt: skip
def test_a_setting_inside_or_around_another_key_fails(extra):
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    found = problems("codex", rec)
    assert [p for p in found if OVERLAP in p] and [p for p in found if ODD in p], found


def test_a_setting_under_a_feature_already_switched_off_fails():
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", "features.apps.x=false"]  # the record switches features.apps off
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", "features.MOCK=false", "-c", "features.MOCK.x.y=false"]
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]


@pytest.mark.parametrize("extra", ["features.multi_agent =false", " features.memories=false", "features.apps\t=false"])
def test_a_key_that_differs_only_by_surrounding_space_is_set_twice(extra):
    """A key with space around it names the same setting."""
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    found = problems("codex", rec)
    assert f"launch: 1 {REPEAT}" in found and not [p for p in found if OVERLAP in p], found


@pytest.mark.parametrize("extra", ['features."multi_agent".x=false', "features.'memories'.enabled=false",
                                   "features. multi_agent_v2 .x=false", 'features."apps" . "x"=false'])  # fmt: skip
def test_a_quoted_or_spaced_spelling_of_a_path_is_that_path(extra):
    """The audit does not rely on how Codex reads a quoted name: either way, no key may sit on a checked key's path."""
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]
    rec = codex_record()
    rec["launch"]["argv"][2:2] = ["-c", extra]
    assert problems("codex", rec) == [f"launch: 2 {OVERLAP}"]


@pytest.mark.parametrize("extra", ['features."multi_agent"=false', "features. memories=false", "features.'apps' =false"])
def test_a_quoted_or_spaced_spelling_of_a_key_is_set_twice(extra):
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    assert problems("codex", rec) == [f"launch: 1 {REPEAT}"]


@pytest.mark.parametrize("extra", ["features.multi_agent_v3=false", "features.multi_agentx=false", "features.memories_v2=false"])
def test_a_sibling_key_that_shares_a_name_prefix_passes(extra):
    """`features.multi_agent` is a prefix of `features.multi_agent_v2` as text, not as a path."""
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", extra]
    assert problems("codex", rec) == []


def test_a_repeated_required_setting_still_counts_once():
    rec = codex_record()
    rec["launch"]["argv"] += ["-c", "features.multi_agent=false", "-c", "features.multi_agent=false"]
    assert problems("codex", rec) == [f"launch: 1 {REPEAT}"]


# Finding 3: a flag that takes a value, given last with no value, counts as an argument the audit does not know.


@pytest.mark.parametrize("kind, record, flag", [("codex", codex_record, f) for f in sorted(audit.CODEX_VALUED)]
                         + [("claude", claude_record, f) for f in sorted(audit.CLAUDE_VALUED)])  # fmt: skip
def test_a_valued_flag_with_no_value_is_unknown(kind, record, flag):
    rec = record()
    assert run(kind, rec)["passed"]
    rec["launch"]["argv"].append(flag)
    assert problems(kind, rec) == ["launch: 1 argument(s) the audit does not know"]


# Finding 4: a record of the wrong shape gives a fixed-wording problem; nothing raises.

LAUNCH_SHAPE = "launch: the record is not a JSON object"
FIN_SHAPE = "finalization: the record is not a JSON object"
ATT_SHAPE = "finalization: the attestation is not a JSON object"
OUTCOME_SHAPE = "finalization: the outcome is not a JSON object"
PRIVATE = "/MOCK/lane-home/SENTINEL"
NO_MODEL = {"claude": f"launch: model is not {audit.CLAUDE_MODEL}", "codex": f"launch: model is not {audit.CODEX_MODEL}"}


def malformed(rec, part):
    if part == "launch a list":
        rec["launch"] = [PRIVATE, *rec["launch"]["argv"]]
    elif part == "finalization a list":
        rec["fin"] = [PRIVATE, rec["fin"]]
    elif part == "attestation a string":
        rec["fin"]["attestation"] = PRIVATE
    elif part == "outcome a string":
        rec["fin"]["outcome"] = PRIVATE
    return rec


# The fields each audit reads: Opus's attestation, and Sol's outcome and attestation.
MALFORMED = [(kind, record, part, problem) for kind, record in (("claude", claude_record), ("codex", codex_record))
             for part, problem in (("launch a list", LAUNCH_SHAPE), ("finalization a list", FIN_SHAPE),
                                   ("attestation a string", ATT_SHAPE), ("outcome a string", OUTCOME_SHAPE))
             if kind == "codex" or part != "outcome a string"]  # fmt: skip


@pytest.mark.parametrize("kind, record, part, problem", MALFORMED)
def test_a_malformed_record_gives_a_fixed_problem(kind, record, part, problem):
    out = run(kind, malformed(record(), part))
    assert not out["passed"] and problem in out["problems"], out["problems"]
    assert all("SENTINEL" not in p and "MOCK" not in p for p in out["problems"]), out["problems"]
    assert out["model_served"] in (None, audit.CLAUDE_MODEL, audit.CODEX_MODEL)
    if part in ("finalization a list", "attestation a string"):
        assert out["attested"] is False


@pytest.mark.parametrize("kind, record", [("claude", claude_record), ("codex", codex_record)])
@pytest.mark.parametrize("argv", [5, None, "MOCK", {"MOCK": 1}])
def test_a_launch_whose_arguments_are_no_list_fails(kind, record, argv):
    rec = record()
    rec["launch"]["argv"] = argv
    out = run(kind, rec)
    assert not out["passed"] and NO_MODEL[kind] in out["problems"]


@pytest.mark.parametrize("kind", [[], ["MOCK"], {"MOCK": 1}])
def test_a_codex_item_whose_type_is_no_string_counts_as_a_tool(kind):
    for event in ("item.completed", "item.started"):
        rec = codex_record()
        rec["events"].insert(3, {"type": event, "item": {"type": kind}})
        out = run("codex", rec)
        assert not out["passed"] and out["tool_calls"] == 1, out["problems"]
        assert problems("codex", rec) == ["the context called tools or raised errors: 1 kind(s) of item beyond messages, "
                                          "reasoning and to-do notes"]  # fmt: skip


def test_a_missing_finalization_still_fails_as_before():
    out = audit.claude(stream(claude_record()["events"]), claude_record()["launch"], None, SANDBOX)
    assert out["problems"] == [f"finalization: no attestation for {audit.CLAUDE_MODEL}"]
    out = audit.codex(stream(codex_record()["events"]), codex_record()["launch"], None, SANDBOX)
    assert out["problems"] == ["finalization: outcome is not ok"]


BOTH = [("claude", claude_record), ("codex", codex_record)]
NO_OBJECT = [[], ["MOCK"], "", "MOCK", 0, 5, 1.5, True, False]
NO_ATTESTATION = f"finalization: no attestation for {audit.CLAUDE_MODEL}"
NO_OUTCOME = "finalization: outcome is not ok"


@pytest.mark.parametrize("value", NO_OBJECT)
def test_a_record_or_field_of_any_other_json_type_gives_its_fixed_problem(value):
    """Each wrong type, empty ones too, raises its fixed problem, then whatever the field's absence raises."""
    for kind, record in BOTH:
        rec = record()
        rec["launch"] = value
        assert problems(kind, rec)[0] == LAUNCH_SHAPE
        rec = record()
        rec["fin"] = value
        assert problems(kind, rec) == [FIN_SHAPE, NO_ATTESTATION if kind == "claude" else NO_OUTCOME]
    rec = claude_record()
    rec["fin"]["attestation"] = value
    assert problems("claude", rec) == [ATT_SHAPE, NO_ATTESTATION]
    rec = codex_record()
    rec["fin"]["attestation"] = value
    assert problems("codex", rec) == [ATT_SHAPE]
    rec = codex_record()
    rec["fin"]["outcome"] = value
    assert problems("codex", rec) == [OUTCOME_SHAPE, NO_OUTCOME]


def test_a_field_that_is_absent_or_null_raises_no_shape_problem():
    rec = codex_record()
    rec["fin"]["attestation"] = None
    assert problems("codex", rec) == []
    del rec["fin"]["attestation"]
    assert problems("codex", rec) == []
    rec["fin"]["outcome"] = None
    assert problems("codex", rec) == [NO_OUTCOME]
    rec = claude_record()
    rec["fin"]["attestation"] = None
    assert problems("claude", rec) == [NO_ATTESTATION]
    for kind, record in BOTH:
        rec = record()
        rec["launch"] = None
        found = problems(kind, rec)
        assert found and LAUNCH_SHAPE not in found


# The rest of verify-malformed's audit lines: no record that parses as JSON makes the audit raise.

UNREAD = "line(s) that do not read as one JSON object"
DEEP = "[" * 100_000 + "]" * 100_000
LONG_NUMBER = '{"type": "MOCK", "n": ' + "1" * 5_000 + "}"


def audit_text(kind, text, rec):
    return (audit.claude if kind == "claude" else audit.codex)(text, rec["launch"], rec["fin"], SANDBOX)


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("lines, count", [([DEEP], 1), ([LONG_NUMBER], 1), ([DEEP, LONG_NUMBER, "1" * 5_000], 3)])
def test_a_stream_line_the_parser_cannot_read_fails_the_context(kind, record, lines, count):
    rec = record()
    text = "\n".join(lines) + "\n" + stream(rec["events"]) + "\n".join(lines)
    out = audit_text(kind, text, rec)
    assert out["problems"] == [f"stream: {2 * count} {UNREAD}"] and not out["passed"] and out["final"] == FINAL
    assert audit.events(text) == rec["events"]


@pytest.mark.parametrize("kind, record", BOTH)
def test_a_stream_line_that_holds_no_json_or_no_object_fails_the_context(kind, record):
    """Round 7: a non-blank line that is not exactly one JSON object fails the context."""
    rec = record()
    text = "MOCK not json\n[1, 2]\n\n" + stream(rec["events"]) + '"MOCK"\n{"type": "MOCK", "n": \n'
    out = audit_text(kind, text, rec)
    assert out["problems"] == [f"stream: 4 {UNREAD}"] and not out["passed"] and out["final"] == FINAL
    assert audit.events(text) == rec["events"]


@pytest.mark.parametrize("tools", [5, True, 1.5, [["Read"]], [{"name": "Read"}], ["Read", ["Bash"]]])
def test_an_init_whose_tools_hold_no_set_of_names_fails(tools):
    rec = claude_record()
    of_type(rec["events"], "system", "init")["tools"] = tools
    assert problems("claude", rec) == ["stream: init lists 1 tool(s) beyond the three file-reading tools"]


@pytest.mark.parametrize("tools, beyond", [(None, 0), ([], 0), ("", 0), (0, 0), ({"Read": 1}, 0), (["Glob", "Read"], 0), ("Read", 4),
                                           (["Read", "Bash"], 1), ([1, "Read", None], 2), ({"Bash": 1, "Read": 2}, 1)])  # fmt: skip
def test_an_init_whose_tools_read_as_a_set_keeps_its_verdict(tools, beyond):
    """What the audit made of each value before it guarded the ones that raised."""
    rec = claude_record()
    of_type(rec["events"], "system", "init")["tools"] = tools
    expected = [f"stream: init lists {beyond} tool(s) beyond the three file-reading tools"] if beyond else []
    assert problems("claude", rec) == expected


@pytest.mark.parametrize("content", [5, True, 1.5, "MOCK", {"type": "text", "text": "MOCK"}, None])
def test_a_message_whose_content_is_no_list_holds_no_tool_call(content):
    rec = claude_record()
    rec["events"].insert(1, {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": content}})
    out = run("claude", rec)
    assert out["passed"] and out["problems"] == [] and out["tool_calls"] == 0


def test_a_lone_tool_block_in_place_of_the_content_list_counts():
    """Fix run 8, audit-c: a tool block written as one object, not a list, is still a tool (this test's sibling
    above pinned it as none while it guarded the values that raised)."""
    rec = claude_record()
    block = {"type": "tool_use", "name": "Read"}
    rec["events"].insert(1, {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": block}})
    out = run("claude", rec)
    assert out["problems"] == ["the context called 1 tool(s)"] and out["tool_calls"] == 1


@pytest.mark.parametrize("name", [None, 5, ["MOCK"], {"MOCK": 1}])
def test_a_tool_call_whose_name_is_no_text_still_counts(name):
    rec = claude_record()
    of_type(rec["events"], "assistant")["message"]["content"].append({"type": "tool_use", "name": name})
    out = run("claude", rec)
    assert out["problems"] == ["the context called 1 tool(s)"] and out["tool_calls"] == 1


@pytest.mark.parametrize("usage", [[audit.CLAUDE_MODEL], audit.CLAUDE_MODEL, 5, True, 1.5, None, {}, [], ""])
def test_a_result_whose_usage_is_no_object_of_that_model_fails(usage):
    rec = claude_record()
    of_type(rec["events"], "result")["modelUsage"] = usage
    assert problems("claude", rec) == [f"stream: usage does not list only {audit.CLAUDE_MODEL}"]


NOT_SANDBOX = "launch: the working folder is not the sandbox"
NO_FOLDER = ["/MOCK\x00sandbox", "\x00", "\ud800", SANDBOX + "\x00", 5, True, 1.5, [SANDBOX], {SANDBOX: SANDBOX}, None, ""]


@pytest.mark.parametrize("folder", NO_FOLDER)
def test_a_folder_that_is_no_path_is_not_the_sandbox(folder):
    for kind, record in BOTH:
        rec = record()
        rec["launch"]["cwd"] = folder
        assert problems(kind, rec) == [NOT_SANDBOX]
    rec = claude_record()
    of_type(rec["events"], "system", "init")["cwd"] = folder
    assert problems("claude", rec) == ["stream: init's working folder is not the sandbox"]
    rec = claude_record()
    set_after(rec["launch"]["argv"], "--add-dir", folder)
    assert problems("claude", rec) == ["launch: --add-dir names a folder other than the sandbox"]


def test_the_sandbox_under_another_spelling_is_still_the_sandbox(tmp_path):
    (tmp_path / "sandbox").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "sandbox")
    for kind, record in BOTH:
        rec = record()
        rec["launch"]["cwd"] = str(tmp_path / "link")
        for e in rec["events"]:
            if e.get("subtype") == "init":
                e["cwd"] = str(tmp_path / "sandbox" / ".." / "link")
        if kind == "claude":
            set_after(rec["launch"]["argv"], "--add-dir", str(tmp_path / "sandbox") + "/")
        fn = audit.claude if kind == "claude" else audit.codex
        for sandbox in (tmp_path / "sandbox", str(tmp_path / "link")):
            out = fn(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)
            assert out["passed"], out["problems"]


@pytest.mark.parametrize("flag, problem", [("--settings", "launch: --settings holds more than environment variables"),
                                           ("--mcp-config", "launch: --mcp-config names a server")])  # fmt: skip
@pytest.mark.parametrize("payload", [DEEP, "1" * 5_000, '{"env": ' + DEEP + "}"])
def test_an_inline_setting_the_parser_cannot_read_fails(flag, problem, payload):
    rec = claude_record()
    set_after(rec["launch"]["argv"], flag, payload)
    assert problems("claude", rec) == [problem]


def deepest(before: str, after: str) -> str:
    """`before` and `after` around a nest of lists nine tenths as deep as the deepest this Python parses as JSON."""
    low, high = 1, 200_000
    while high - low > 1:
        mid = (low + high) // 2
        try:
            json.loads(before + "[" * mid + "]" * mid + after)
            low = mid
        except RecursionError:
            high = mid
    depth = low * 9 // 10
    return before + "[" * depth + "]" * depth + after


def test_a_value_nested_as_deep_as_the_parser_reads_does_not_raise():
    """Python parses nests that it cannot write out again: the audit never writes out a value it only counts."""
    rec = codex_record()
    line = deepest('{"type": "item.completed", "item": {"type": ', "}}")
    out = audit_text("codex", stream(rec["events"][:3]) + line + "\n" + stream(rec["events"][3:]), rec)
    assert out["problems"] == ["the context called tools or raised errors: 1 kind(s) of item beyond messages, "
                               "reasoning and to-do notes"] and out["tool_calls"] == 1  # fmt: skip
    rec = claude_record()
    message = '{"type": "assistant", "message": {"id": "%s", "model": "%s", "content": [{"type": "tool_use", "name": ' % (MESSAGE_ID, audit.CLAUDE_MODEL)
    line = deepest(message, "}]}}")
    out = audit_text("claude", stream(rec["events"][:1]) + line + "\n" + stream(rec["events"][1:]), rec)
    assert out["problems"] == ["the context called 1 tool(s)"] and out["tool_calls"] == 1
    for kind, record in BOTH:
        rec = record()
        rec["launch"] = json.loads(deepest('{"cwd": "%s", "argv": ["MOCK", ' % SANDBOX, "]}"))
        found = problems(kind, rec)
        assert NO_MODEL[kind] in found and NOT_SANDBOX not in found


TEXTS = ["", "\x00", "\ud800", SANDBOX, FINAL, "Read", "-c", "--json", "features.memories=false", "agent_message", "error"]
KEYS = st.text(max_size=4) | st.sampled_from(["type", "item", "argv", "env"])
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=8)
    | st.sampled_from(TEXTS),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(KEYS, inner, max_size=3),
    max_leaves=6,
)  # fmt: skip


def nodes(obj, path=()):
    """The path to every value in a JSON-like object, containers and leaves alike."""
    yield path
    for k, v in obj.items() if isinstance(obj, dict) else enumerate(obj) if isinstance(obj, list) else ():
        yield from nodes(v, (*path, k))


def replaced(rec, path, value):
    rec = copy.deepcopy(rec)
    holder = rec
    for k in path[:-1]:
        holder = holder[k]
    holder[path[-1]] = value
    return rec


# Every place in a clean record but the list of events itself, which the stream's lines stand for.
PLACES = [(kind, path) for kind, record in BOTH for path in nodes(record()) if path and path != ("events",)]


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(PLACES), JSON_VALUES)
def test_no_json_value_in_any_place_of_a_record_makes_the_audit_raise(place, value):
    kind, path = place
    out = run(kind, replaced((claude_record if kind == "claude" else codex_record)(), path, value))
    assert out["passed"] == (not out["problems"]) and all(isinstance(p, str) for p in out["problems"])
    assert out["model_served"] in (None, audit.CLAUDE_MODEL, audit.CODEX_MODEL) and isinstance(out["final"], str)
    assert isinstance(out["tool_calls"], int) and out["attested"] in (True, False)


@pytest.mark.parametrize("value", [None, True, 5, 1.5, "", "\x00", [], [[]], [{}], {}, {"type": []}, {"MOCK": {"MOCK": []}}])
def test_each_place_of_a_record_takes_each_json_type_without_raising(value):
    assert len(PLACES) > 100
    for kind, path in PLACES:
        out = run(kind, replaced((claude_record if kind == "claude" else codex_record)(), path, value))
        assert out["passed"] == (not out["problems"]), (kind, path)
        assert all(isinstance(p, str) and "MOCK" not in p for p in out["problems"]), (kind, path, out["problems"])


# Finding 5: the audit reads the JSON event stream, so the launch must ask for one; no git check is required.


def test_a_codex_launch_without_json_fails():
    rec = codex_record()
    drop_config(rec["launch"]["argv"], "--json")
    assert problems("codex", rec) == ["launch: --json missing"]


def test_a_codex_launch_without_the_git_repository_switch_passes():
    rec = codex_record()
    drop_config(rec["launch"]["argv"], "--skip-git-repo-check")
    assert problems("codex", rec) == []

"""Round-8 audit rules, on MOCK records: an Opus context fails on tool evidence in any envelope Claude Code writes it in
(an assistant's `tool_use` or `server_tool_use` block, a user message's `tool_result` block, a `tool_progress` event, a
partial `stream_event`), counted once per tool-use id, and on a result that counts other than one turn; its stream holds
init before any assistant, user or result event and ends with its one result. A Sol stream starts its one thread before
its turn and ends with the turn's completion. No decode in the audit takes NaN, Infinity or -Infinity at any depth. And
Codex's answer file counts as inside the sandbox whenever one of its folders is the sandbox, however its path spells it."""

from __future__ import annotations

import json
import os
import unicodedata

import pytest

from cutoff import audit
from test_audit import FINAL, MESSAGE_ID, SANDBOX, claude_record, codex_record, run, set_after, stream

TOOLS = "the context called {n} tool(s)"
USERS = "stream: {n} user event(s)"  # wave 2: any user event fails (tests/test_r8b_auditb.py)
BEFORE_INIT = "stream: an assistant, user, result or stream event before init"  # wave 2's wording
RESULT_LAST = "stream: the result is not the last event"
TURNS = "stream: the result does not give 1 as its number of turns"  # wave 2's wording
BEFORE_THREAD = "stream: an event comes before the thread starts"  # wave 2: the thread's start comes first
THREAD_FIRST = "stream: a turn starts before the thread"
COMPLETED_LAST = "stream: an event follows the turn's completion"
NOT_ONE = "stream: {n} line(s) that do not read as one JSON object"
ANSWER_FILE = "launch: --output-last-message is not an absolute path outside the sandbox"
BOTH = [("claude", claude_record), ("codex", codex_record)]


def problems(kind, rec, text=None, sandbox=SANDBOX):
    fn = audit.claude if kind == "claude" else audit.codex
    out = fn(stream(rec["events"]) if text is None else text, rec["launch"], rec["fin"], sandbox)
    assert out["passed"] == (not out["problems"])
    return out["problems"]


def result_of(rec) -> dict:
    return next(e for e in rec["events"] if e.get("type") == "result")


# A1: affirmative tool evidence in each envelope Claude Code writes it in fails the context, once per tool-use id.

USER_RESULT = {"type": "user", "message": {"role": "user", "content": [
    {"type": "tool_result", "tool_use_id": "MOCK-toolu-1", "content": "MOCK file text"}]}}  # fmt: skip
PROGRESS = {"type": "tool_progress", "tool_use_id": "MOCK-toolu-1", "tool_name": "Read", "elapsed_time_seconds": 1}
START = {"type": "stream_event", "event": {"type": "content_block_start", "index": 1,
                                           "content_block": {"type": "tool_use", "id": "MOCK-toolu-1", "name": "Read", "input": {}}}}  # fmt: skip
DELTA = {"type": "stream_event", "event": {"type": "content_block_delta", "index": 1,
                                           "delta": {"type": "tool_use", "id": "MOCK-toolu-1", "name": "Read"}}}  # fmt: skip
SERVER = {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": [
    {"type": "server_tool_use", "id": "MOCK-srvtoolu-1", "name": "web_search", "input": {"query": "MOCK"}}]}}  # fmt: skip
EVIDENCE = {"a tool_result in a user message": USER_RESULT, "a tool_progress event": PROGRESS,
            "a partial stream_event that starts a tool_use block": START, "a partial stream_event whose delta is a tool_use block": DELTA,
            "a server_tool_use block": SERVER}  # fmt: skip


@pytest.mark.parametrize("name", EVIDENCE)
def test_tool_evidence_in_each_envelope_fails_an_opus_context(name):
    """Sol's replays: each passed with zero tool calls."""
    rec = claude_record()
    rec["events"].insert(2, json.loads(json.dumps(EVIDENCE[name])))
    out = run("claude", rec)
    users = [USERS.format(n=1)] if EVIDENCE[name]["type"] == "user" else []  # wave 2: a user event fails on its own too
    assert out["problems"] == [*users, TOOLS.format(n=1)] and out["tool_calls"] == 1 and out["final"] == FINAL


def test_one_tool_use_counts_once_in_every_envelope():
    rec = claude_record()
    call = {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": [
        {"type": "tool_use", "id": "MOCK-toolu-1", "name": "Read", "input": {}}]}}  # fmt: skip
    rec["events"][1:1] = [START, call, PROGRESS, USER_RESULT, call]
    out = run("claude", rec)
    assert out["problems"] == [USERS.format(n=1), TOOLS.format(n=1)] and out["tool_calls"] == 1


def test_each_tool_use_id_counts_and_evidence_with_no_id_counts_on_its_own():
    rec = claude_record()
    other = json.loads(json.dumps(USER_RESULT))
    other["message"]["content"][0]["tool_use_id"] = "MOCK-toolu-2"
    rec["events"][1:1] = [USER_RESULT, other, {"type": "tool_progress"}, {"type": "tool_progress", "tool_use_id": 5}]
    out = run("claude", rec)
    assert out["problems"] == [USERS.format(n=2), TOOLS.format(n=4)] and out["tool_calls"] == 4


# Wave 2: a user event fails and a control_request of any subtype is tool evidence (tests/test_r8b_auditb.py), so the
# two user events and the control_request left this list.
@pytest.mark.parametrize("event", [
    {"type": "stream_event", "event": {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}},
    {"type": "stream_event", "event": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "MOCK"}}},
    {"type": "stream_event", "event": "MOCK"},
    {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}},
    {"type": "command_lifecycle"},
    {"type": "system", "subtype": "thinking_tokens"},
    {"type": "MOCK"},
])  # fmt: skip
def test_bookkeeping_events_with_no_tool_evidence_still_pass(event):
    rec = claude_record()
    rec["events"].insert(2, event)
    assert problems("claude", rec) == []


@pytest.mark.parametrize("value", [2, 0, 3, None, "1", 1.0, True, [1], {"n": 1}])
def test_a_result_that_counts_other_than_one_turn_fails(value):
    rec = claude_record()
    result_of(rec)["num_turns"] = value
    assert problems("claude", rec) == [TURNS]


def test_a_result_of_one_turn_passes_and_one_with_no_count_fails():
    """Wave 2: the result must give the integer 1; one that gives no count fails."""
    rec = claude_record()
    result_of(rec)["num_turns"] = 1
    assert problems("claude", rec) == []
    del result_of(rec)["num_turns"]
    assert problems("claude", rec) == [TURNS]


def test_the_result_before_init_or_before_the_answer_fails():
    """Sol's replays: both orders passed."""
    rec = claude_record()
    rec["events"].insert(0, rec["events"].pop())
    assert problems("claude", rec) == [BEFORE_INIT, RESULT_LAST]
    rec = claude_record()
    rec["events"].insert(1, rec["events"].pop())
    assert problems("claude", rec) == [RESULT_LAST]


@pytest.mark.parametrize("event, extra", [
    ({"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": []}}, []),
    ({"type": "user", "message": {"role": "user", "content": "MOCK"}}, [USERS.format(n=1)]),  # wave 2: a user event fails
])  # fmt: skip
def test_an_assistant_or_user_event_before_init_fails(event, extra):
    rec = claude_record()
    rec["events"].insert(0, event)
    assert problems("claude", rec) == [BEFORE_INIT, *extra]


@pytest.mark.parametrize("event", [{"type": "rate_limit_event"}, {"type": "system", "subtype": "MOCK"}, {"type": "MOCK"},
                                   {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": []}}])  # fmt: skip
def test_any_event_after_the_result_fails(event):
    rec = claude_record()
    rec["events"].append(event)
    assert problems("claude", rec) == [RESULT_LAST]


def test_the_measured_opus_dry_run_order_passes():
    """The study's own Opus dry runs (driver's counts, 8 December): a system event before init, three thinking-token
    events, two assistant messages (a thinking block, then the text), a rate-limit event, then the result of one turn."""
    rec = claude_record()
    init, answer, result = rec["events"]
    thinking = {"type": "assistant", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": [{"type": "thinking", "thinking": ""}]}}
    result["num_turns"] = 1
    rec["events"] = [{"type": "system", "subtype": "ui_invalidate"}, init, *[{"type": "system", "subtype": "thinking_tokens"}] * 3,
                     thinking, answer, {"type": "rate_limit_event"}, result]  # fmt: skip
    out = run("claude", rec)
    assert out["passed"] and out["final"] == FINAL and out["tool_calls"] == 0, out["problems"]


def test_blank_and_unread_lines_after_the_result_do_not_count_as_events():
    rec = claude_record()
    assert problems("claude", rec, stream(rec["events"]) + "\n \r\n\t\n") == []
    assert problems("claude", rec, stream(rec["events"]) + "MOCK\n") == [NOT_ONE.format(n=1)]


# A5: Codex starts its one thread before its turn, and the turn's completion is the last event.


def test_a_thread_started_after_the_turn_fails():
    """Sol's replay: moving the sole thread.started after turn.completed passed."""
    rec = codex_record()
    rec["events"].append(rec["events"].pop(0))
    assert problems("codex", rec) == [BEFORE_THREAD, THREAD_FIRST, COMPLETED_LAST]
    rec = codex_record()
    rec["events"].insert(2, rec["events"].pop(0))
    assert problems("codex", rec) == [BEFORE_THREAD, THREAD_FIRST]


@pytest.mark.parametrize("event", [
    {"type": "item.completed", "item": {"type": "reasoning", "text": "MOCK"}},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "MOCK after"}},
    {"type": "error", "message": "Reconnecting... 1/5"},
])  # fmt: skip
def test_any_event_after_the_turn_completes_fails(event):
    rec = codex_record()
    rec["events"].append(event)
    out = run("codex", rec)
    assert out["problems"] == [COMPLETED_LAST] and out["final"] == FINAL


def test_a_notice_before_the_thread_fails():
    """Wave 2: the thread's start must be the stream's first event (no measured stream holds one before it)."""
    rec = codex_record()
    rec["events"].insert(0, {"type": "error", "message": "Reconnecting... 1/5"})
    assert problems("codex", rec) == [BEFORE_THREAD]


def test_the_measured_sol_dry_run_order_passes():
    """The study's own Sol dry runs (driver's counts, 8 December): thread, turn, one agent message, completion."""
    rec = codex_record()
    rec["events"] = [e for e in rec["events"] if e.get("item", {}).get("type") != "reasoning"]
    assert [e["type"] for e in rec["events"]] == ["thread.started", "turn.started", "item.completed", "turn.completed"]
    assert problems("codex", rec) == []


# A3: no decode in the audit takes NaN, Infinity or -Infinity, at any depth; a number too large for a float is Infinity.

CONSTANTS = ["NaN", "Infinity", "-Infinity", "1e999", "-1e999"]


def nest(value: str, depth: int) -> str:
    return "[" * depth + value + "]" * depth


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("constant", CONSTANTS)
@pytest.mark.parametrize("depth", [0, 3])
def test_a_constant_json_lacks_in_a_separate_event_fails(kind, record, constant, depth):
    """Sol's replay: `"mock": NaN` inside a clean event passed both audits."""
    rec = record()
    holder = {"type": "rate_limit_event"} if kind == "claude" else {"type": "item.completed", "item": {"type": "reasoning", "text": "MOCK"}}
    line = json.dumps(holder)[:-1] + ', "mock": ' + nest(constant, depth) + "}"
    text = stream(rec["events"][:2]) + line + "\n" + stream(rec["events"][2:])
    assert problems(kind, rec, text) == [NOT_ONE.format(n=1)]
    assert audit.events(text) == rec["events"]


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("constant", CONSTANTS)
def test_a_constant_json_lacks_inside_a_clean_event_fails(kind, record, constant):
    rec = record()
    at = 1
    line = json.dumps(rec["events"][at])[:-1] + ', "mock": {"x": [' + constant + "]}}"
    text = stream(rec["events"][:at]) + line + "\n" + stream(rec["events"][at + 1 :])
    found = problems(kind, rec, text)
    assert NOT_ONE.format(n=1) in found and all("MOCK" not in p for p in found), found


@pytest.mark.parametrize("value", ["1e308", "-1e308", "0.0", "-0.0", "1e-999", "12345678901234567890"])
def test_a_large_or_small_finite_number_still_reads(value):
    rec = codex_record()
    line = '{"type": "item.completed", "item": {"type": "reasoning", "text": "MOCK", "n": ' + value + "}}"
    assert problems("codex", rec, stream(rec["events"][:2]) + line + "\n" + stream(rec["events"][2:])) == []


@pytest.mark.parametrize("constant", CONSTANTS)
@pytest.mark.parametrize("flag, payload, problem", [
    ("--settings", '{"env": {"CLAUDE_CODE_RETRY_WATCHDOG": "0", "MOCK": %s}}', "launch: --settings holds more than environment variables"),
    ("--settings", '{"env": %s}', "launch: --settings holds more than environment variables"),
    ("--mcp-config", '{"mcpServers": {"MOCK": %s}}', "launch: --mcp-config names a server"),
    ("--mcp-config", '{"mcpServers": %s}', "launch: --mcp-config names a server"),
])  # fmt: skip
def test_a_constant_json_lacks_in_an_inline_setting_fails(constant, flag, payload, problem):
    rec = claude_record()
    set_after(rec["launch"]["argv"], flag, payload % constant)
    assert problems("claude", rec) == [problem]


# A4: Codex's answer file lies outside the sandbox only when no folder on its path is the sandbox, by identity.


def alias_of(path, spelled) -> str:
    """`spelled` when the file system finds `path` under it, else skip: a case-sensitive or normalizing-sensitive file
    system has no such alias."""
    try:
        same = os.path.samestat(os.stat(path), os.stat(spelled))
    except OSError:
        same = False
    if not same:
        pytest.skip("this file system does not alias the two spellings")
    return str(spelled)


def answer_problems(answer, sandbox, cwd=None):
    rec = codex_record()
    rec["launch"]["cwd"] = str(cwd or sandbox)
    set_after(rec["launch"]["argv"], "--output-last-message", str(answer))
    return audit.codex(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)["problems"]


def test_a_case_alias_of_the_sandbox_holds_no_answer_file(tmp_path):
    """Sol's replay: `MockSandbox` and `mOCKsANDBOX` share a folder on the review's file system."""
    sandbox = tmp_path / "MockSandbox"
    sandbox.mkdir()
    alias = alias_of(sandbox, tmp_path / "mOCKsANDBOX")
    assert answer_problems(f"{alias}/last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(f"{alias}/sub/deeper/last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(alias, sandbox) == [ANSWER_FILE]


def test_a_case_alias_of_a_folder_above_the_sandbox_holds_no_answer_file(tmp_path):
    sandbox = tmp_path / "MockParent" / "sandbox"
    sandbox.mkdir(parents=True)
    alias = alias_of(tmp_path / "MockParent", tmp_path / "mOCKpARENT")
    assert answer_problems(f"{alias}/sandbox/last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(f"{alias}/SANDBOX/last.md", sandbox) == [ANSWER_FILE]


def test_a_normalization_alias_of_the_sandbox_holds_no_answer_file(tmp_path):
    nfc = unicodedata.normalize("NFC", "café-sandbox")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    sandbox = tmp_path / nfc
    sandbox.mkdir()
    alias = alias_of(sandbox, tmp_path / nfd)
    assert answer_problems(f"{alias}/last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(f"{sandbox}/last.md", alias) == [ANSWER_FILE]


def test_a_symlinked_folder_above_the_sandbox_holds_no_answer_file(tmp_path):
    sandbox = tmp_path / "real" / "sandbox"
    sandbox.mkdir(parents=True)
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    assert answer_problems(tmp_path / "alias" / "sandbox" / "last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(sandbox / "last.md", tmp_path / "alias" / "sandbox") == [ANSWER_FILE]


def test_an_answer_file_outside_the_sandbox_passes_though_it_does_not_exist(tmp_path):
    sandbox = tmp_path / "MockSandbox"
    sandbox.mkdir()
    (tmp_path / "job").mkdir()
    (tmp_path / "MockSandbox2").mkdir()
    for answer in (tmp_path / "job" / "last.md", tmp_path / "job" / "missing" / "deeper" / "last.md", tmp_path / "last.md",
                   tmp_path / "MockSandbox2" / "last.md", tmp_path / "MockSandbox" / ".." / "job" / "last.md"):  # fmt: skip
        assert not answer.exists()
        assert answer_problems(answer, sandbox) == [], answer


def test_a_case_alias_of_the_working_folder_still_fails_as_another_folder(tmp_path):
    """A sibling that keeps its verdict: the working folder must be the sandbox's own spelling, after symlinks resolve."""
    sandbox = tmp_path / "MockSandbox"
    sandbox.mkdir()
    alias = alias_of(sandbox, tmp_path / "mOCKsANDBOX")
    rec = codex_record()
    rec["launch"]["cwd"] = alias
    out = audit.codex(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)
    assert out["problems"] == ["launch: the working folder is not the sandbox"]


# The audit judges decoded strings: an escape in a stream line changes nothing it reads.


def escaped(text: str, letter: str) -> str:
    return text.replace(letter, "\\u%04x" % ord(letter), 1)


def test_an_escaped_type_or_model_reads_as_its_decoded_text():
    rec = claude_record()
    line = escaped(json.dumps(PROGRESS), "_")
    assert '"tool\\u005fprogress"' in line
    assert problems("claude", rec, stream(rec["events"][:2]) + line + "\n" + stream(rec["events"][2:])) == [TOOLS.format(n=1)]
    line = escaped(json.dumps(USER_RESULT), "t")
    assert problems("claude", rec, stream(rec["events"][:2]) + line + "\n" + stream(rec["events"][2:])) == [USERS.format(n=1), TOOLS.format(n=1)]
    text = escaped(stream(rec["events"]), "c")  # the first "c" is in "claude-opus-5-5"'s init
    assert "\\u0063" in text and problems("claude", rec, text) == []
    rec = codex_record()
    line = escaped(json.dumps({"type": "item.completed", "item": {"type": "command_execution"}}), "_")
    assert problems("codex", rec, stream(rec["events"][:2]) + line + "\n" + stream(rec["events"][2:])) == [
        "the context called tools or raised errors: 1 kind(s) of item beyond messages, reasoning and to-do notes"]
    line = escaped(json.dumps({"type": "thread.started"}), "h")
    text = line + "\n" + stream(rec["events"][1:])
    assert problems("codex", rec, text) == []

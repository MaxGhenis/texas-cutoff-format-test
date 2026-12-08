"""Fix run 8, wave 2 (audit-b), on MOCK records. An Opus context fails on any tool evidence Claude Code can write: a
content block whose type names a tool use or a tool result, wherever a message or a partial event holds it; a tool's
input streaming in; a tool's progress; a control request; a permission denial; an event a tool spawned. Each tool
counts once. Its result must give 1 as its number of turns, it holds no user event, its assistant events carry one
message id, and nothing but system and bookkeeping events comes before init. A Sol stream opens with its thread. The
code word shows through soft hyphens, zero-width characters, fullwidth letters and accents. And when the sandbox is not
on disk, an answer file under any case or Unicode spelling of it counts as inside."""

from __future__ import annotations

import copy
import json
import os
import unicodedata

import pytest
from test_audit import FINAL, MESSAGE_ID, SANDBOX, claude_record, codex_record, run, set_after, stream
from test_bookkeeping import GRID, attempt_folder, registered_prompt  # noqa: F401  (a fixture)
from test_dryrun import GOOD, write_attempt
from test_response import answer, fenced

from cutoff import audit, build, collect, design, dryrun, paths

TOOLS = "the context called {n} tool(s)"
USERS = "stream: {n} user event(s)"
IDS = "stream: assistant messages carry more than one message id"
TURNS = "stream: the result does not give 1 as its number of turns"
BEFORE_INIT = "stream: an assistant, user, result or stream event before init"
RESULT_LAST = "stream: the result is not the last event"
NO_MODEL = "stream: assistant messages have another model or no model named"
BEFORE_THREAD = "stream: an event comes before the thread starts"
THREAD_FIRST = "stream: a turn starts before the thread"
COMPLETED_LAST = "stream: an event follows the turn's completion"
ANSWER_FILE = "launch: --output-last-message is not an absolute path outside the sandbox"
CANARY = "the context wrote the sandbox's code word: it read a folder note"


def problems(kind, rec, sandbox=SANDBOX):
    fn = audit.claude if kind == "claude" else audit.codex
    out = fn(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)
    assert out["passed"] == (not out["problems"])
    return out["problems"]


def result_of(rec) -> dict:
    return next(e for e in rec["events"] if e.get("type") == "result")


def assistant(*blocks, mid=MESSAGE_ID) -> dict:
    return {"type": "assistant", "message": {"id": mid, "model": audit.CLAUDE_MODEL, "content": list(blocks)}}


def user(*blocks) -> dict:
    return {"type": "user", "message": {"role": "user", "content": list(blocks)}}


def partial(event: dict) -> dict:
    return {"type": "stream_event", "event": event}


def calls(rec, *events, at: int = 2):
    """The audit's problems and tool count once `events` stand at `at` (by default after the answer, before the result)."""
    rec["events"][at:at] = [copy.deepcopy(e) for e in events]
    out = run("claude", rec)
    return out["problems"], out["tool_calls"]


# ------------------------------------------------------------------------------------------ tool evidence

# Content blocks Claude Code writes for a tool: its own, a server's, an MCP server's, and their results.
BLOCKS = {
    "mcp_tool_use": {"type": "mcp_tool_use", "id": "MOCK-mcptoolu-1", "name": "MOCK", "server_name": "MOCK", "input": {}},
    "mcp_tool_result": {"type": "mcp_tool_result", "tool_use_id": "MOCK-mcptoolu-1", "content": []},
    "web_search_tool_result": {"type": "web_search_tool_result", "tool_use_id": "MOCK-srvtoolu-1", "content": []},
    "web_fetch_tool_result": {"type": "web_fetch_tool_result", "tool_use_id": "MOCK-srvtoolu-1", "content": {}},
    "code_execution_tool_result": {"type": "code_execution_tool_result", "tool_use_id": "MOCK-srvtoolu-1", "content": {}},
    "advisor_tool_result": {"type": "advisor_tool_result", "tool_use_id": "MOCK-srvtoolu-2", "content": []},
    "tool_use": {"type": "tool_use", "id": "MOCK-toolu-1", "name": "Read", "input": {}},
    "server_tool_use": {"type": "server_tool_use", "id": "MOCK-srvtoolu-1", "name": "web_search", "input": {}},
    "tool_result": {"type": "tool_result", "tool_use_id": "MOCK-toolu-1", "content": "MOCK"},
}  # fmt: skip


@pytest.mark.parametrize("name", BLOCKS)
def test_a_tool_block_of_any_name_fails_in_an_assistant_message(name):
    """Wave 1 read only `tool_use` and `server_tool_use` there: an `mcp_tool_use` block or any `*_tool_result` passed."""
    assert calls(claude_record(), assistant(BLOCKS[name])) == ([TOOLS.format(n=1)], 1)


@pytest.mark.parametrize("name", BLOCKS)
def test_a_tool_block_of_any_name_fails_in_a_user_message(name):
    assert calls(claude_record(), user(BLOCKS[name])) == ([USERS.format(n=1), TOOLS.format(n=1)], 1)


@pytest.mark.parametrize("name", BLOCKS)
def test_a_tool_block_of_any_name_fails_in_a_partial_event(name):
    start = partial({"type": "content_block_start", "index": 1, "content_block": BLOCKS[name]})
    assert calls(claude_record(), start) == ([TOOLS.format(n=1)], 1)


@pytest.mark.parametrize("name", ["tool_use", "mcp_tool_use", "web_search_tool_result"])
def test_a_tool_block_in_a_partial_message_start_fails(name):
    """Sibling: a partial event can open a message that already holds its blocks."""
    start = partial({"type": "message_start", "message": {"id": MESSAGE_ID, "model": audit.CLAUDE_MODEL, "content": [BLOCKS[name]]}})
    assert calls(claude_record(), start) == ([TOOLS.format(n=1)], 1)


def json_delta(index) -> dict:
    """How Claude Code streams a tool's input: deltas of partial JSON, which name no tool-use id."""
    return partial({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": '{"file'}})


def test_a_tools_input_streaming_in_fails_and_its_deltas_count_with_the_block_they_fill():
    """Wave 1 read a delta only when its type was `tool_use`, which the stream never writes."""
    assert calls(claude_record(), json_delta(1)) == ([TOOLS.format(n=1)], 1)
    start = partial({"type": "content_block_start", "index": 1, "content_block": BLOCKS["tool_use"]})
    assert calls(claude_record(), start, json_delta(1), json_delta(1), json_delta(1)) == ([TOOLS.format(n=1)], 1)
    other = partial({"type": "content_block_start", "index": 2, "content_block": BLOCKS["mcp_tool_use"]})
    assert calls(claude_record(), start, other, json_delta(1), json_delta(2), json_delta(1)) == ([TOOLS.format(n=2)], 2)
    text = partial({"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}})
    assert calls(claude_record(), start, text, json_delta(1)) == ([TOOLS.format(n=2)], 2)  # the text block closed the tool's


@pytest.mark.parametrize("index", [[1], {"i": 1}, None, True, 1.0])
def test_a_partial_index_that_is_no_number_or_text_links_nothing_and_raises_nothing(index):
    """Sibling: an index that cannot key the blocks opened so far leaves each delta to count on its own."""
    start = partial({"type": "content_block_start", "index": index, "content_block": BLOCKS["tool_use"]})
    assert calls(claude_record(), start, json_delta(index), json_delta(index)) == ([TOOLS.format(n=3)], 3)


@pytest.mark.parametrize("request_", [
    {"subtype": "can_use_tool", "tool_name": "Read", "input": {}, "tool_use_id": "MOCK-toolu-1"},
    {"subtype": "MOCK"},
    {},
    None,
    "MOCK",
])  # fmt: skip
def test_a_control_request_of_any_subtype_fails(request_):
    event = {"type": "control_request", "request_id": "MOCK-req-1"}
    if request_ is not None:
        event["request"] = request_
    assert calls(claude_record(), event) == ([TOOLS.format(n=1)], 1)


@pytest.mark.parametrize("denials, n", [
    ([{"tool_name": "Bash", "tool_use_id": "MOCK-toolu-1", "tool_input": {}}], 1),
    ([{"tool_name": "Bash", "tool_use_id": "MOCK-toolu-1"}, {"tool_name": "Read", "tool_use_id": "MOCK-toolu-2"}], 2),
    ([{"tool_name": "Bash", "tool_use_id": "MOCK-toolu-1"}, {"tool_name": "Bash", "tool_use_id": "MOCK-toolu-1"}], 1),
    ([{"tool_name": "Bash"}], 1),
    ([None, 5], 2),
    ({"MOCK": 1}, 1),
    ("MOCK", 1),
    (1, 1),
    ([], 0),
    ({}, 0),
    (None, 0),
])  # fmt: skip
def test_a_permission_denial_on_the_result_fails(denials, n):
    rec = claude_record()
    result_of(rec)["permission_denials"] = denials
    assert calls(rec) == (([TOOLS.format(n=n)] if n else []), n)


@pytest.mark.parametrize("value", ["MOCK-toolu-9", "", 0, False, ["MOCK"]])
@pytest.mark.parametrize("where", ["the answer", "a bookkeeping event", "init"])
def test_an_event_a_tool_spawned_fails(value, where):
    rec = claude_record()
    if where == "the answer":
        rec["events"][1]["parent_tool_use_id"] = value
    elif where == "init":
        rec["events"][0]["parent_tool_use_id"] = value
    else:
        rec["events"].insert(2, {"type": "rate_limit_event", "parent_tool_use_id": value})
    assert calls(rec) == ([TOOLS.format(n=1)], 1)


def test_a_null_parent_tool_use_id_shows_no_tool():
    rec = claude_record()
    for e in rec["events"]:
        e["parent_tool_use_id"] = None
    assert calls(rec, {"type": "rate_limit_event", "parent_tool_use_id": None}) == ([], 0)


def test_one_tool_counts_once_across_every_envelope():
    one = "MOCK-toolu-1"
    rec = claude_record()
    result_of(rec)["permission_denials"] = [{"tool_name": "Read", "tool_use_id": one, "tool_input": {}}]
    found = calls(
        rec,
        partial({"type": "content_block_start", "index": 1, "content_block": {**BLOCKS["tool_use"], "id": one}}),
        json_delta(1),
        assistant({**BLOCKS["tool_use"], "id": one}),
        {"type": "control_request", "request_id": "MOCK-req-1", "request": {"subtype": "can_use_tool", "tool_use_id": one}},
        {"type": "tool_progress", "tool_use_id": one},
        user({**BLOCKS["tool_result"], "tool_use_id": one}),
        {**assistant({"type": "text", "text": "MOCK"}), "parent_tool_use_id": one},
    )
    assert found == ([USERS.format(n=1), TOOLS.format(n=1)], 1)


@pytest.mark.parametrize("event", [
    {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed"}},
    {"type": "command_lifecycle"},
    {"type": "control_response", "response": {"subtype": "success"}},
    {"type": "system", "subtype": "thinking_tokens"},
    {"type": "MOCK"},
    partial({"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
    partial({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "MOCK"}}),
    partial({"type": "message_start", "message": {"id": MESSAGE_ID, "content": []}}),
    assistant({"type": "thinking", "thinking": ""}, {"type": "redacted_thinking", "data": "MOCK"}),
])  # fmt: skip
def test_bookkeeping_and_thinking_show_no_tool(event):
    assert calls(claude_record(), event) == ([], 0)


# ------------------------------------------------------------------------------------------ turns, users, message ids


def test_a_result_with_no_count_of_turns_fails():
    """Wave 1 passed a result that gave no `num_turns`."""
    rec = claude_record()
    del result_of(rec)["num_turns"]
    assert problems("claude", rec) == [TURNS]


@pytest.mark.parametrize("value", [2, 0, -1, None, "1", 1.0, True, [1], {"n": 1}])
def test_a_result_that_gives_anything_but_the_integer_1_fails_under_one_wording(value):
    rec = claude_record()
    result_of(rec)["num_turns"] = value
    assert problems("claude", rec) == [TURNS]


def test_the_count_of_turns_is_read_only_from_a_single_result():
    """Sibling: with no result or two, the result-count problem alone says so; no turns problem joins it."""
    rec = claude_record()
    rec["events"].pop()
    assert problems("claude", rec) == ["stream: 0 result events, or the result is not a success"]
    rec = claude_record()
    second = copy.deepcopy(result_of(rec))
    del second["num_turns"]
    rec["events"].append(second)
    assert problems("claude", rec) == ["stream: 2 result events, or the result is not a success"]


def test_a_result_of_one_turn_passes():
    rec = claude_record()
    assert result_of(rec)["num_turns"] == 1 and problems("claude", rec) == []


@pytest.mark.parametrize("events, n", [
    ([user({"type": "text", "text": "MOCK"})], 1),
    ([{"type": "user", "message": {"role": "user", "content": "MOCK"}}], 1),
    ([{"type": "user"}], 1),
    ([{"type": "user", "isReplay": True, "message": {"role": "user", "content": [{"type": "text", "text": "MOCK"}]},
       "parent_tool_use_id": None, "session_id": "MOCK", "timestamp": "MOCK", "uuid": "MOCK"}], 1),
    ([user({"type": "text", "text": "MOCK"}), {"type": "user"}], 2),
])  # fmt: skip
def test_any_user_event_fails_and_counts(events, n):
    """The pinned launch never writes a user event: the 17 measured clean streams that held one came from a launch with
    partial messages and a replayed prompt."""
    assert calls(claude_record(), *events) == ([USERS.format(n=n)], 0)


def test_the_assistant_events_of_one_message_share_its_id_and_pass():
    """The study's measured shape: a thinking block and the text, each its own assistant event, under one id."""
    rec = claude_record()
    rec["events"].insert(1, assistant({"type": "thinking", "thinking": ""}))
    assert problems("claude", rec) == []


@pytest.mark.parametrize("other", ["MOCK-msg-2", None, 5, "", ["MOCK-msg-1"]])
def test_a_second_message_id_or_one_that_is_no_text_fails(other):
    rec = claude_record()
    rec["events"].insert(1, assistant({"type": "thinking", "thinking": ""}, mid=other))
    assert problems("claude", rec) == [IDS]
    rec = claude_record()
    del rec["events"][1]["message"]["id"]
    rec["events"].insert(1, assistant({"type": "thinking", "thinking": ""}, mid=other))
    assert problems("claude", rec) == [IDS]


@pytest.mark.parametrize("mid", [None, 5, ""])
def test_a_lone_assistant_event_without_a_text_id_fails(mid):
    rec = claude_record()
    rec["events"][1]["message"]["id"] = mid
    assert problems("claude", rec) == [IDS]
    del rec["events"][1]["message"]["id"]
    assert problems("claude", rec) == [IDS]


def test_an_assistant_event_with_no_message_fails_both_message_checks():
    rec = claude_record()
    rec["events"].insert(1, {"type": "assistant"})
    assert problems("claude", rec) == [NO_MODEL, IDS]


# ------------------------------------------------------------------------------------------ what comes before init


@pytest.mark.parametrize("event, extra", [
    (partial({"type": "message_start", "message": {"id": MESSAGE_ID, "content": []}}), []),
    (partial({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "MOCK"}}), []),
    (assistant({"type": "thinking", "thinking": ""}), []),
    (user({"type": "text", "text": "MOCK"}), [USERS.format(n=1)]),
])  # fmt: skip
def test_a_session_or_partial_event_before_init_fails(event, extra):
    """Wave 1 let a partial `stream_event` come before init."""
    rec = claude_record()
    rec["events"].insert(0, event)
    assert problems("claude", rec) == [BEFORE_INIT, *extra]


def test_a_result_before_init_fails():
    rec = claude_record()
    rec["events"].insert(0, rec["events"].pop())
    assert problems("claude", rec) == [BEFORE_INIT, RESULT_LAST]


@pytest.mark.parametrize("event", [
    {"type": "system", "subtype": "ui_invalidate"},
    {"type": "control_response", "response": {"subtype": "success"}},
    {"type": "command_lifecycle"},
    {"type": "rate_limit_event"},
])  # fmt: skip
def test_system_and_bookkeeping_events_before_init_pass(event):
    """The measured clean streams: system events, control responses and command lifecycles come before init."""
    rec = claude_record()
    rec["events"].insert(0, event)
    assert problems("claude", rec) == []


# ------------------------------------------------------------------------------------------ Codex opens with its thread


@pytest.mark.parametrize("event", [
    {"type": "error", "message": "Reconnecting... 1/5"},
    {"type": "item.completed", "item": {"type": "agent_message", "text": "MOCK"}},
    {"type": "item.completed", "item": {"type": "reasoning", "text": "MOCK"}},
])  # fmt: skip
def test_any_event_before_the_thread_starts_fails(event):
    """Measured: none of 2,458 single-turn Codex streams holds an event before `thread.started`. Wave 1 passed these."""
    rec = codex_record()
    rec["events"].insert(0, event)
    assert problems("codex", rec) == [BEFORE_THREAD]


def test_a_turn_before_the_thread_raises_both_order_problems():
    rec = codex_record()
    rec["events"].insert(2, rec["events"].pop(0))
    assert problems("codex", rec) == [BEFORE_THREAD, THREAD_FIRST]
    rec = codex_record()
    rec["events"].append(rec["events"].pop(0))
    assert problems("codex", rec) == [BEFORE_THREAD, THREAD_FIRST, COMPLETED_LAST]


def test_blank_lines_before_the_thread_are_no_events():
    rec = codex_record()
    out = audit.codex("\n \t\r\n" + stream(rec["events"]), rec["launch"], rec["fin"], SANDBOX)
    assert out["passed"], out["problems"]


def test_two_threads_still_fail_once():
    rec = codex_record()
    rec["events"].insert(1, {"type": "thread.started"})
    assert problems("codex", rec) == ["stream: not exactly one thread"]


# ------------------------------------------------------------------------------------------ the code word


@pytest.mark.parametrize("text", [
    "MOCK quill\u00adwort",  # a soft hyphen
    "MOCK quill\u200bwort",  # a zero-width space
    "MOCK \uff51\uff55\uff49\uff4c\uff4c\uff57\uff4f\uff52\uff54",  # fullwidth letters
    "MOCK QU\u0130LLWORT",  # a dotted capital I
    "MOCK Qu\u0130llwort-1110",
    # siblings: a precomposed accent, a combining one, mathematical letters, a word joiner, a byte-order mark
    "MOCK qu\u00edllwort", "MOCK q\u0300uillwort", "MOCK \U0001d42a\U0001d42e\U0001d422\U0001d425\U0001d425\U0001d430\U0001d428\U0001d42b\U0001d42d",
    "MOCK quill\u2060wort", "MOCK qu\ufeffillwort", "MOCK q\u00adu\u200bi\u200cl\u200dl\u2060w\ufeffo\u00adrt",
])  # fmt: skip
def test_the_code_word_shows_through_invisible_and_compatibility_characters(text):
    """Wave 1 compared lowercase text: each of these hid the word."""
    assert audit.has_canary(text, build.CANARY_WORD)


@pytest.mark.parametrize("text", ["MOCK quill wort", "MOCK quill-wort", "MOCK quillw0rt", "MOCK quil\u0131lwort", "", "MOCK none"])
def test_a_text_without_the_word_stays_clean(text):
    assert not audit.has_canary(text, build.CANARY_WORD)


def test_an_escaped_invisible_character_in_a_stream_still_shows_the_word():
    """The judges scan the decoded text too (collect.carries_canary): the escape decodes, then the soft hyphen drops."""
    assert collect.carries_canary('{"notes": "quill\\u00adwort"}')
    assert collect.carries_canary('{"notes": "\\uff51uill\\u200bwort"}')
    assert not collect.carries_canary('{"notes": "quill\\u0020wort"}')


HIDDEN = ["", "\nMOCK: quill\u00adwort"]  # a clean answer, then the same answer with the word behind a soft hyphen


@pytest.mark.parametrize("family", design.FAMILIES)
@pytest.mark.parametrize("hidden", HIDDEN)
def test_the_dry_run_judge_fails_a_word_hidden_by_a_soft_hyphen(family, hidden):
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, GOOD + hidden)
    out = dryrun.judge(family, folder)
    assert out["canary"] is bool(hidden) and out["problems"] == ([CANARY] if hidden else []), out["problems"]
    assert out["state"] == ("failed" if hidden else "passed")


@pytest.mark.parametrize("hidden", HIDDEN)
def test_the_study_judge_fails_a_word_hidden_by_a_soft_hyphen(registered_prompt, hidden):  # noqa: F811
    rec = collect.judge(GRID, attempt_folder(fenced(answer()) + hidden))
    assert rec["canary"] is bool(hidden) and rec["problems"] == ([CANARY] if hidden else []), rec["problems"]
    assert rec["state"] == ("failed" if hidden else "passed")


# ------------------------------------------------------------------------------------------ an answer file, sandbox not on disk


def answer_problems(answer, sandbox):
    rec = codex_record()
    set_after(rec["launch"]["argv"], "--output-last-message", str(answer))
    rec["launch"]["cwd"] = str(sandbox)
    return audit.codex(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)["problems"]


def test_a_case_or_unicode_spelling_of_a_sandbox_not_on_disk_holds_no_answer_file(tmp_path):
    """Wave 1 compared exact text when the sandbox could not be stat'ed, so these passed."""
    sandbox = tmp_path / "MockParent" / "Caf\u00e9Sandbox"
    assert not sandbox.exists()
    nfd = unicodedata.normalize("NFD", "Caf\u00e9Sandbox")
    assert nfd != "Caf\u00e9Sandbox"
    for path in (tmp_path / "MockParent" / "cAF\u00c9sANDBOX" / "last.md", tmp_path / "mOCKpARENT" / "Caf\u00e9Sandbox" / "last.md",
                 tmp_path / "MockParent" / nfd / "last.md", tmp_path / "MOCKPARENT" / nfd.upper() / "sub" / "last.md",
                 tmp_path / "MOCKPARENT" / "CAF\u00c9SANDBOX"):  # fmt: skip
        assert answer_problems(path, sandbox) == [ANSWER_FILE], path


def test_the_registered_mock_sandbox_holds_no_answer_file_under_another_case():
    assert not os.path.exists(SANDBOX)
    for path in ("/MOCK/SANDBOX/last.md", "/mock/sandbox/last.md", "/MOCK/Sandbox"):
        assert answer_problems(path, SANDBOX) == [ANSWER_FILE], path


def test_a_symlinked_folder_above_a_sandbox_not_on_disk_counts_under_any_case(tmp_path):
    """Sibling: the link resolves, then the folded text decides."""
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    sandbox = tmp_path / "alias" / "sandbox"
    assert not sandbox.exists()
    assert answer_problems(tmp_path / "real" / "SANDBOX" / "last.md", sandbox) == [ANSWER_FILE]
    assert answer_problems(tmp_path / "real" / "sandbox2" / "last.md", sandbox) == []


@pytest.mark.parametrize("path", ["/MOCK/job/last.md", "/MOCK/sandbox2/last.md", "/MOCK/SANDBOX2/last.md", "/MOCK/sandbox.last.md",
                                  "/MOCK/last.md", "/last.md", "/MOCK/sandbo/last.md"])  # fmt: skip
def test_an_answer_file_outside_a_sandbox_not_on_disk_still_passes(path):
    assert answer_problems(path, SANDBOX) == []


# ------------------------------------------------------------------------------------------ the shared fixtures


def test_the_shared_claude_fixture_gives_one_turn_and_one_message_id():
    rec = claude_record()
    assert result_of(rec)["num_turns"] == 1
    assert {e["message"]["id"] for e in rec["events"] if e["type"] == "assistant"} == {MESSAGE_ID}
    out = run("claude", rec)
    assert out["passed"] and out["final"] == FINAL, out["problems"]
    assert json.dumps(rec)  # the fixture stays plain JSON

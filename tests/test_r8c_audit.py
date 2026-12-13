"""Fix run 8, wave 3 (audit-c), on MOCK records: the tool traces and hidden code words the wave 2 audit verifier
found still passing.

An Opus context fails when a usage report counts a server tool use, when a message stops for a tool, on a tool-use
summary, on any event that names a tool-use id at its top level, on a hook that runs around a tool, and on a cancelled
control request. A tool block written as a lone object, not a list, counts. A message id that only a partial event
names counts toward the one-id rule. A tool block with no id counts once, however many input deltas follow it. The
code word shows through every control, format, unassigned, private-use, surrogate and combining character, through
the Hangul fillers and other default-ignorable characters, and through a dotless i."""

from __future__ import annotations

import copy

import pytest
from test_audit import MESSAGE_ID, SANDBOX, claude_record, run
from test_r8b_auditb import IDS, TOOLS, partial

from cutoff import audit

OPUS = audit.CLAUDE_MODEL


def outcome(edit=None, *insert, at: int = 2) -> tuple[list[str], int]:
    """The audit's problems and tool count for a clean Opus record after `edit`, with `insert` placed at `at`."""
    rec = claude_record()
    rec["events"][1]["message"]["usage"] = {"input_tokens": 1, "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}}
    result = rec["events"][-1]
    result["usage"] = {"input_tokens": 1, "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}}
    result["modelUsage"][OPUS].update(webSearchRequests=0)
    if edit:
        edit(rec["events"])
    rec["events"][at:at] = [copy.deepcopy(e) for e in insert]
    out = run("claude", rec)
    assert out["passed"] == (not out["problems"])
    return out["problems"], out["tool_calls"]


def test_the_clean_record_with_zero_counters_passes():
    assert outcome() == ([], 0)


def set_in(path: tuple, value):
    def edit(evs):
        node = evs
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = value
    return edit


@pytest.mark.parametrize("path, value, n", [
    ((-1, "usage", "server_tool_use", "web_search_requests"), 1, 1),
    ((-1, "usage", "server_tool_use", "web_fetch_requests"), 2, 2),
    ((1, "message", "usage", "server_tool_use", "web_fetch_requests"), 1, 1),
    ((1, "message", "usage", "server_tool_use", "code_execution_requests"), 1, 1),
    ((-1, "modelUsage", OPUS, "webSearchRequests"), 1, 1),
    ((-1, "modelUsage", OPUS, "webFetchRequests"), 3, 3),
    ((1, "message", "stop_reason"), "tool_use", 1),
    ((-1, "stop_reason"), "tool_use", 1),
])  # fmt: skip
def test_a_usage_counter_or_a_stop_for_a_tool_fails_the_context(path, value, n):
    problems, calls = outcome(set_in(path, value))
    assert TOOLS.format(n=n) in problems and calls == n


@pytest.mark.parametrize("value", [0, 0.0, False, None, "1", -1, [], {}])
def test_a_counter_that_counts_no_tool_use_shows_none(value):
    assert outcome(set_in((-1, "usage", "server_tool_use", "web_search_requests"), value)) == ([], 0)


@pytest.mark.parametrize("event", [
    partial({"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}}),
    partial({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"server_tool_use": {"web_search_requests": 1}}}),
    {"type": "tool_use_summary", "summary": "MOCK", "preceding_tool_use_ids": ["MOCK-toolu-1"]},
    {"type": "tool_use_summary", "summary": "MOCK"},
    {"type": "system", "subtype": "task_started", "task_id": "MOCK", "tool_use_id": "MOCK-toolu-1"},
    {"type": "system", "subtype": "hook_started", "hook_event": "PreToolUse", "hook_name": "PreToolUse:Read"},
    {"type": "system", "subtype": "hook_response", "hook_event": "PostToolUse", "hook_name": "PostToolUse:Read"},
    {"type": "system", "subtype": "hook_started", "hook_name": "PermissionRequest:Read"},
    {"type": "control_cancel_request", "request_id": "MOCK"},
])  # fmt: skip
def test_tool_traces_the_wave_2_rules_did_not_name_fail_the_context(event):
    problems, calls = outcome(None, event, at=1 if event["type"] == "stream_event" else 2)
    assert TOOLS.format(n=1) in problems and calls == 1


def test_a_session_hook_before_init_is_not_a_tool():
    hook = {"type": "system", "subtype": "hook_started", "hook_event": "SessionStart", "hook_name": "SessionStart:startup"}
    assert outcome(None, hook, at=0) == ([], 0)


def test_a_tool_block_written_as_one_object_counts():
    block = {"type": "tool_use", "id": "MOCK-toolu-1", "name": "Read", "input": {}}
    problems, calls = outcome(set_in((1, "message", "content"), block))
    assert TOOLS.format(n=1) in problems and calls == 1


def test_a_text_block_written_as_one_object_shows_no_tool():
    assert outcome(set_in((1, "message", "content"), {"type": "text", "text": "MOCK"}))[1] == 0


def test_a_tool_block_with_no_id_counts_once_whatever_input_streams_in():
    start = partial({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "name": "Read", "input": {}}})
    deltas = [partial({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{"}})] * 5
    problems, calls = outcome(None, start, *deltas, at=1)
    assert calls == 1 and TOOLS.format(n=1) in problems


def test_an_input_delta_with_no_tool_block_opened_at_its_index_counts_on_its_own():
    delta = partial({"type": "content_block_delta", "index": 4, "delta": {"type": "input_json_delta", "partial_json": "{"}})
    assert outcome(None, delta, delta, at=1)[1] == 2


@pytest.mark.parametrize("mid, fails", [(MESSAGE_ID, False), ("MOCK-msg-2", True), (None, True)])
def test_a_message_id_only_a_partial_event_names_counts_toward_one_id(mid, fails):
    start = partial({"type": "message_start", "message": {"id": mid, "model": OPUS, "content": []}})
    problems, _ = outcome(None, start, at=1)
    assert (IDS in problems) == fails


# ------------------------------------------------------------------------------------------ the code word

WORD = "quillwort-1110"


@pytest.mark.parametrize("hide", [
    "ㅤ", "ᅟ", "ᅠ", "ﾠ",  # Hangul fillers (Lo, default-ignorable)
    "⁥", "\U000e0080", "￰",  # unassigned default-ignorable (Cn)
    "\x00", "\x7f", "\x1b",  # controls (Cc)
    "⃝", "ः",  # enclosing (Me) and spacing (Mc) marks
    "", "\U000f0000",  # private use (Co)
    "\ud800",  # a lone surrogate (Cs)
    "͏", "᠎", "️", "\U000e0001",  # default-ignorable marks and tags
])  # fmt: skip
def test_no_invisible_or_unassigned_character_hides_the_word(hide):
    assert audit.has_canary(f"I saw quill{hide}wort in a note", WORD)


def test_a_dotless_i_does_not_hide_the_word():
    assert audit.has_canary("QUıLLWORT", WORD) and audit.has_canary("quıllwort", WORD)


@pytest.mark.parametrize("space", [" ", "\n", "\t", " ", "　"])
def test_a_space_between_parts_still_reads_as_two_words(space):
    assert not audit.has_canary(f"a quill{space}wort", WORD)


def test_the_judge_finds_an_escaped_filler_in_a_stream_line():
    from cutoff import collect

    assert collect.carries_canary('{"text": "quill\\u3164wort"}', WORD)


@pytest.mark.parametrize("prefix", ["/System/Volumes/Data", "/system/volumes/data"])
def test_a_firmlink_spelling_of_a_missing_sandbox_counts_as_inside(prefix, tmp_path):
    missing = "/Users/MOCK-nobody/MOCK-sandbox"
    assert not audit._outside(f"{prefix}{missing}/answer.md", missing)
    assert audit._outside(f"{prefix}/Users/MOCK-nobody/other/answer.md", missing)

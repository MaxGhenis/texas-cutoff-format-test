"""Round-7 audit rules, on MOCK records: every non-blank stream line must read as exactly one JSON object (both
models); a Codex event must be of a type Codex documents, and an item event must hold an item object; the two notices
of a dropped connection hold no control character or invisible line break after their fixed words; Codex's answer is
the last agent message of its turn; and a launch's inline settings and Codex's answer file stay where Subfleet puts
them."""

from __future__ import annotations

import json
import os

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cutoff import audit
from test_audit import FINAL, SANDBOX, claude_record, codex_record, run, set_after, stream

BOTH = [("claude", claude_record), ("codex", codex_record)]
NOT_ONE = "stream: {n} line(s) that do not read as one JSON object"
EVENT = "stream: {n} event(s) of a type Codex does not document or with no item object"
ITEM_PROBLEM = "the context called tools or raised errors: 1 kind(s) of item beyond messages, reasoning and to-do notes"


def problems(kind, rec, text=None):
    fn = audit.claude if kind == "claude" else audit.codex
    out = fn(stream(rec["events"]) if text is None else text, rec["launch"], rec["fin"], SANDBOX)
    assert out["passed"] == (not out["problems"])
    return out["problems"]


def tool_call(kind) -> dict:
    if kind == "claude":
        return {"type": "assistant", "message": {"model": audit.CLAUDE_MODEL, "content": [{"type": "tool_use", "name": "Bash"}]}}
    return {"type": "item.completed", "item": {"type": "command_execution", "command": "cat MOCK"}}


def with_line(rec, line: str) -> str:
    """The record's stream with `line` standing after its first event."""
    return stream(rec["events"][:1]) + line + "\n" + stream(rec["events"][1:])


# A1: a line is the text between two "\n"; after one trailing "\r" and the spaces and tabs around it, it is blank or
# exactly one JSON object.


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("shape", ["text after", "text before", "two on one line", "a CR between two", "a space between two"])
def test_a_tool_call_that_shares_its_line_fails_the_context(kind, record, shape):
    call = json.dumps(tool_call(kind))
    line = {"text after": call + " MOCK", "text before": "MOCK warning: " + call, "two on one line": call + call,
            "a CR between two": call + "\r" + json.dumps({"type": "MOCK"}), "a space between two": call + " " + call}[shape]  # fmt: skip
    rec = record()
    assert problems(kind, rec, with_line(rec, call)) != []  # on a line of its own the call fails as a tool call
    assert problems(kind, rec, with_line(rec, line)) == [NOT_ONE.format(n=1)]


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("line", ["MOCK not json", "[1, 2]", "[]", '"MOCK"', "5", "null", "true", '{"type": "MOCK", "n": ',
                                  '{"type": "res', "{} {}", "{}]", "\r{}", "{}\r\r", "\x0b{}", "{}\x0c", "\u00a0{}", "{}\u2028",
                                  "\ufeff{}", "\x00", "\r\r", "NaN"])  # fmt: skip
def test_any_line_that_is_not_blank_or_one_object_fails_the_context(kind, record, line):
    rec = record()
    assert problems(kind, rec) == []
    assert problems(kind, rec, with_line(rec, line)) == [NOT_ONE.format(n=1)]


@pytest.mark.parametrize("kind, record", BOTH)
@pytest.mark.parametrize("blank", ["", " ", "\t", " \t  ", "\r", " \t\r"])
def test_a_blank_line_counts_for_nothing(kind, record, blank):
    rec = record()
    assert problems(kind, rec, blank + "\n" + with_line(rec, blank) + blank) == []


@pytest.mark.parametrize("kind, record", BOTH)
def test_an_event_with_spaces_tabs_or_a_line_feed_after_a_carriage_return_around_it_is_read(kind, record):
    rec = record()
    text = "".join(f" \t{json.dumps(e)}\t \r\n" for e in rec["events"])
    out = (audit.claude if kind == "claude" else audit.codex)(text, rec["launch"], rec["fin"], SANDBOX)
    assert out["passed"] and out["final"] == FINAL, out["problems"]
    assert audit.events(text) == rec["events"]
    rec["events"].insert(1, tool_call(kind))
    padded = "".join(f" {json.dumps(e)}\t\r\n" for e in rec["events"])
    assert problems(kind, rec, padded) == problems(kind, rec) != []


@pytest.mark.parametrize("kind, record", BOTH)
def test_every_such_line_counts_under_one_problem(kind, record):
    rec = record()
    deep = "[" * 100_000 + "]" * 100_000
    text = "MOCK\n[1]\n" + deep + "\n" + stream(rec["events"]) + '{"n": ' + "1" * 5_000 + "}\n" + "{}{}"
    assert problems(kind, rec, text) == [NOT_ONE.format(n=5)]


@pytest.mark.parametrize("kind, record", BOTH)
def test_a_line_that_names_a_key_twice_fails_the_context(kind, record):
    """A parser keeps the last of two members with one name, so a second member could hide a tool call. Measured on
    the lane streams of 8 December: of 575,562 Codex lines, only 3,160 web_search item lines repeat a key (`id`, with
    two different values), and a web search fails a context anyway; none of 2,480,874 Claude lines repeats one."""
    call = tool_call(kind)
    key = "message" if kind == "claude" else "item"
    harmless = {"model": audit.CLAUDE_MODEL, "content": []} if kind == "claude" else {"type": "reasoning", "text": "MOCK"}
    top = json.dumps(call)[:-1] + f', "{key}": ' + json.dumps(harmless) + "}"
    assert json.loads(top)[key] == harmless  # read naively, the call is gone
    tool, other = ("tool_use", "text") if kind == "claude" else ("command_execution", "reasoning")
    inner = json.dumps(call).replace(f'"type": "{tool}"', f'"type": "{tool}", "type": "{other}"', 1)
    assert json.loads(inner) != call and tool not in json.dumps(json.loads(inner))  # read naively, the call is gone
    rec = record()
    assert problems(kind, rec, with_line(rec, json.dumps(call))) != []
    for line in (top, inner, '{"type": "MOCK", "a": {"b": {"c": 1, "c": 2}}}'):
        assert problems(kind, rec, with_line(rec, line)) == [NOT_ONE.format(n=1)], line
    for line in (top, inner):
        assert audit.events(with_line(rec, line)) == rec["events"]  # the line adds no event, neither half of it


def test_a_web_search_item_that_names_its_id_twice_fails_under_the_line_rule():
    """The only real lines that name a key twice: Codex web_search items with two `id` members. Such a context still
    fails, now under the line rule: the audit reads no event from the line, so `tool_calls` does not count it."""
    rec = codex_record()
    for kind in ("item.started", "item.completed"):
        line = '{"type": "%s", "item": {"id": "MOCK-1", "id": "MOCK-2", "type": "web_search", "query": "MOCK"}}' % kind
        assert problems("codex", rec, with_line(rec, line)) == [NOT_ONE.format(n=1)]
        assert audit.codex(with_line(rec, line), rec["launch"], rec["fin"], SANDBOX)["tool_calls"] == 0


def test_a_line_separator_inside_a_string_is_part_of_its_line():
    rec = codex_record()
    rec["events"][2]["item"]["text"] = "MOCK\u2028\u2029\u0085\r MOCK"
    text = "\n".join(json.dumps(e, ensure_ascii=False) for e in rec["events"]) + "\n"
    assert "\u2028" in text and "\u0085" in text and problems("codex", rec, text) == []
    assert audit.events(text) == rec["events"]


def strip_line(line: str) -> str:
    return (line[:-1] if line.endswith("\r") else line).strip(" \t")


def one_object(line: str) -> bool:
    """An oracle written apart from the audit: after the stripping, the line opens with "{", closes with "}" and parses
    as JSON. Round 8: JSON has no NaN or Infinity, and a number too large for a float reads as Infinity."""
    text = strip_line(line)
    if not (text.startswith("{") and text.endswith("}")):
        return False
    def once(items):
        if len({k for k, _ in items}) != len(items):
            raise ValueError("a key named twice")
        return dict(items)

    def no_constant(name):
        raise ValueError(name)

    def finite(number):
        if float(number) in (float("inf"), float("-inf")):
            raise ValueError(number)
        return float(number)

    try:
        return isinstance(json.loads(text, object_pairs_hook=once, parse_constant=no_constant, parse_float=finite), dict)
    except (ValueError, RecursionError):
        return False


PIECES = st.sampled_from(['{"type": "MOCK"}', "{}", "[1]", '"x"', "5", " ", "\t", "\r", "\x0b", "\x0c", "\u2028", "\u00a0",
                          "MOCK", "{", "}", ",", '"type"', ":", "\ufeff"]) | st.text(max_size=3)  # fmt: skip


@settings(max_examples=400, deadline=None)
@given(st.lists(PIECES, max_size=6).map("".join).filter(lambda s: "\n" not in s))
def test_a_line_counts_unless_it_is_blank_or_one_object(line):
    rec = codex_record()
    expected = [] if strip_line(line) == "" or one_object(line) else [NOT_ONE.format(n=1)]
    found = [p for p in problems("codex", rec, with_line(rec, line)) if p.startswith("stream: ") and "JSON" in p]
    assert found == expected, repr(line)
    if expected == [] and strip_line(line):
        assert json.loads(strip_line(line)) in audit.events(with_line(rec, line))


# A2: a Codex event of a type Codex does not document, or an item event with no item object, fails the context.

DOCUMENTED = ["thread.started", "turn.started", "turn.completed", "turn.failed", "item.started", "item.updated",
              "item.completed", "error"]  # fmt: skip


def test_the_audit_lists_the_event_types_codex_documents():
    assert audit.CODEX_EVENTS == frozenset(DOCUMENTED)


@pytest.mark.parametrize("event", [
    {"type": "item.failed", "item": {"type": "command_execution"}},
    {"type": "item.cancelled", "item": {"type": "command_execution"}},
    {"item": {"type": "command_execution"}},
    {"type": None, "item": {"type": "command_execution"}},
    {"type": "exec_command_begin"},
    {"type": "warning", "message": "MOCK"},
    {"type": "Error", "message": "Reconnecting... 1/5"},
    {"type": "error ", "message": "MOCK"},
    {"type": "thread.started.x"},
    {"type": ""},
    {"type": 5},
    {"type": ["error"]},
    {"type": {"MOCK": 1}},
    {},
])  # fmt: skip
def test_an_event_of_a_type_codex_does_not_document_fails(event):
    rec = codex_record()
    rec["events"].insert(3, event)
    assert problems("codex", rec) == [EVENT.format(n=1)]


@pytest.mark.parametrize("kind", ["item.started", "item.updated", "item.completed"])
@pytest.mark.parametrize("item", ["missing", None, "command_execution", ["MOCK"], 5, True, 1.5, ""])
def test_an_item_event_with_no_item_object_fails(kind, item):
    rec = codex_record()
    event = {"type": kind} if item == "missing" else {"type": kind, "item": item}
    rec["events"].insert(3, event)
    assert problems("codex", rec) == [EVENT.format(n=1)]


def test_each_such_event_counts_under_one_problem():
    rec = codex_record()
    rec["events"][3:3] = [{"type": "item.failed"}, {"type": "item.completed", "item": None}, {"type": "MOCK"}]
    assert problems("codex", rec) == [EVENT.format(n=3)]


@pytest.mark.parametrize("kind", ["item.started", "item.updated", "item.completed"])
def test_each_documented_item_event_with_an_item_object_passes(kind):
    rec = codex_record()
    rec["events"].insert(3, {"type": kind, "item": {"type": "reasoning", "text": "MOCK"}})
    assert problems("codex", rec) == []


def test_the_event_problem_names_no_type():
    rec = codex_record()
    rec["events"].insert(3, {"type": "/MOCK/lane-home/SENTINEL", "item": {"type": "command_execution"}})
    assert all("MOCK" not in p and "SENTINEL" not in p for p in problems("codex", rec))


def test_a_claude_event_of_any_type_raises_no_event_problem():
    """Claude Code's event types change from version to version, so the audit lists none for it. Round 8: a
    `tool_progress` event is tool evidence (tests/test_r8_audit.py), so it left this list; and (wave 2) a
    `control_request` is tool evidence and a `user` event fails (tests/test_r8b_auditb.py), so they left it too."""
    rec = claude_record()
    rec["events"][1:1] = [{"type": t} for t in ("stream_event", "command_lifecycle", "rate_limit_event", "MOCK")]
    assert problems("claude", rec) == []


# A3: the tail after each notice's fixed words holds no control character (C0, DEL, C1), U+2028, U+2029 or U+FEFF.

FORBIDDEN = ["\x00", "\x01", "\t", "\x0b", "\x0c", "\x1b", "\x1f", "\x7f", "\x80", "\x85", "\x9f", "\u2028", "\u2029", "\ufeff"]
RETRY = "stream: 1 error event(s) beyond Codex's reconnecting notice"
FALLBACK = "Falling back from WebSockets to HTTPS transport."


@pytest.mark.parametrize("char", FORBIDDEN)
@pytest.mark.parametrize("where", ["start", "middle", "end"])
def test_a_notice_whose_tail_holds_a_control_or_invisible_character_fails(char, where):
    tail = {"start": char + " 1/5", "middle": " 1/5" + char + "MOCK", "end": " 1/5" + char}[where]
    rec = codex_record()
    rec["events"].insert(2, {"type": "error", "message": "Reconnecting..." + tail})
    assert problems("codex", rec) == [RETRY]
    rec = codex_record()
    rec["events"].insert(3, {"type": "item.completed", "item": {"type": "error", "message": FALLBACK + tail}})
    assert problems("codex", rec) == [ITEM_PROBLEM]


@pytest.mark.parametrize("tail", ["", " 1/5", " 2/5 (unexpected status 503: MOCK, url: https://MOCK.invalid/x)", " \u00e9\u2014\u00a0\u3042",
                                  " \U0001f600", " " + "~" * 199])  # fmt: skip
def test_a_notice_whose_tail_is_printable_still_passes(tail):
    rec = codex_record()
    rec["events"][2:2] = [{"type": "error", "message": "Reconnecting..." + tail},
                          {"type": "item.completed", "item": {"type": "error", "message": FALLBACK + tail}}]  # fmt: skip
    assert problems("codex", rec) == []


def test_the_length_limits_stand():
    assert audit._retry("Reconnecting..." + "x" * 500) and not audit._retry("Reconnecting..." + "x" * 501)
    assert audit._allowed({"type": "error", "message": FALLBACK + "x" * 200})
    assert not audit._allowed({"type": "error", "message": FALLBACK + "x" * 201})


# A4: the answer is the last completed agent message between turn.started and turn.completed, and it must hold text.


def message(text) -> dict:
    return {"type": "item.completed", "item": {"type": "agent_message", "text": text}}


AFTER = "stream: an event follows the turn's completion"


def test_a_message_after_the_turn_is_not_the_answer():
    """Round 8: the turn's completion must be the stream's last event, so the message now fails the context too."""
    rec = codex_record()
    rec["events"].append(message("MOCK after"))
    out = run("codex", rec)
    assert out["problems"] == [AFTER] and out["final"] == FINAL


def test_a_blank_message_after_the_turn_fails_it_only_for_where_it_stands():
    """The blank message is not the answer, so the answer check passes; round 8 fails it for following the completion."""
    rec = codex_record()
    rec["events"].append(message("  \n"))
    out = run("codex", rec)
    assert out["problems"] == [AFTER] and out["final"] == FINAL


@pytest.mark.parametrize("at", [0, 1])
def test_a_message_before_the_turn_is_not_the_answer(at):
    """Wave 2: a message before the thread (at 0) also fails because it comes before the thread starts."""
    rec = codex_record()
    rec["events"].pop(3)
    rec["events"].insert(at, message("MOCK before"))
    assert audit.codex_final(rec["events"]) == ("", "no completed agent message with text")
    before = ["stream: an event comes before the thread starts"] if at == 0 else []
    assert problems("codex", rec) == [*before, "stream: no completed agent message with text"]


def test_the_last_message_in_the_turn_must_hold_text():
    rec = codex_record()
    rec["events"].insert(4, message("  \n"))
    assert problems("codex", rec) == ["stream: no completed agent message with text"]
    rec = codex_record()
    rec["events"].insert(3, message("MOCK earlier"))
    assert run("codex", rec)["final"] == FINAL


@pytest.mark.parametrize("text", [None, 5, ["MOCK"], {"MOCK": 1}])
def test_a_message_whose_text_is_no_string_still_does_not_count(text):
    rec = codex_record()
    rec["events"].insert(4, message(text))
    out = run("codex", rec)
    assert out["passed"] and out["final"] == FINAL


def test_a_started_message_is_not_the_answer():
    rec = codex_record()
    rec["events"].insert(4, {"type": "item.started", "item": {"type": "agent_message", "text": "MOCK started"}})
    assert run("codex", rec)["final"] == FINAL


# A5: Claude's inline setting sets only Subfleet's watchdog variable; Codex's answer file lies outside the sandbox.

ENV = "launch: --settings sets {n} environment variable(s) beyond Subfleet's watchdog"
ANSWER_FILE = "launch: --output-last-message is not an absolute path outside the sandbox"


@pytest.mark.parametrize("value", ["0", "1", "", "MOCK", "600000"])
def test_the_watchdog_variable_passes_with_any_value(value):
    rec = claude_record()
    set_after(rec["launch"]["argv"], "--settings", json.dumps({"env": {"CLAUDE_CODE_RETRY_WATCHDOG": value}}))
    assert problems("claude", rec) == []


@pytest.mark.parametrize("env, n", [
    ({"ANTHROPIC_BASE_URL": "https://MOCK.invalid"}, 1),
    ({"MAX_THINKING_TOKENS": "0"}, 1),
    ({"ANTHROPIC_CUSTOM_HEADERS": "MOCK"}, 1),
    ({"MOCK_WATCHDOG": "0"}, 1),
    ({"claude_code_retry_watchdog": "0"}, 1),
    ({"CLAUDE_CODE_RETRY_WATCHDOG ": "0"}, 1),
    ({"CLAUDE_CODE_RETRY_WATCHDOG": "0", "MOCK_A": "1"}, 1),
    ({"MOCK_A": "1", "MOCK_B": "2"}, 2),
])  # fmt: skip
def test_any_other_variable_fails_and_counts(env, n):
    rec = claude_record()
    set_after(rec["launch"]["argv"], "--settings", json.dumps({"env": env}))
    found = problems("claude", rec)
    assert found == [ENV.format(n=n)]
    assert all("MOCK" not in p and "ANTHROPIC" not in p for p in found)


def test_an_empty_or_malformed_setting_keeps_its_verdict():
    rec = claude_record()
    set_after(rec["launch"]["argv"], "--settings", '{"env": {}}')
    assert problems("claude", rec) == []
    rec = claude_record()
    set_after(rec["launch"]["argv"], "--settings", '{"env": {"MOCK": {"a": 1}}}')
    assert problems("claude", rec) == ["launch: --settings holds more than environment variables"]


@pytest.mark.parametrize("path", [SANDBOX, SANDBOX + "/", SANDBOX + "/AGENTS.md", SANDBOX + "/sub/last.md", "/MOCK/job/../sandbox/last.md",
                                  "last.md", "./last.md", "../job/last.md", "", "~/last.md", "/MOCK/job\x00/last.md"])  # fmt: skip
def test_an_answer_file_inside_the_sandbox_or_not_absolute_fails(path):
    rec = codex_record()
    set_after(rec["launch"]["argv"], "--output-last-message", path)
    found = problems("codex", rec)
    assert found == [ANSWER_FILE]


@pytest.mark.parametrize("path", ["/MOCK/job/last.md", "/MOCK/sandbox2/last.md", "/MOCK/sandbox.last.md", "/MOCK/last.md", "/last.md"])
def test_an_absolute_answer_file_outside_the_sandbox_passes(path):
    rec = codex_record()
    set_after(rec["launch"]["argv"], "--output-last-message", path)
    assert problems("codex", rec) == []


def test_the_sandbox_under_another_spelling_still_holds_no_answer_file(tmp_path):
    (tmp_path / "sandbox").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "sandbox")
    (tmp_path / "job").mkdir()
    cases = ((tmp_path / "link" / "last.md", False), (tmp_path / "sandbox" / "last.md", False),
             (tmp_path / "job" / ".." / "sandbox" / "x", False), (tmp_path / "job" / "last.md", True))  # fmt: skip
    for sandbox in (tmp_path / "sandbox", str(tmp_path / "link")):
        for answer, ok in cases:
            rec = codex_record()
            rec["launch"]["cwd"] = str(tmp_path / "sandbox")
            set_after(rec["launch"]["argv"], "--output-last-message", str(answer))
            out = audit.codex(stream(rec["events"]), rec["launch"], rec["fin"], sandbox)
            assert out["problems"] == ([] if ok else [ANSWER_FILE]), (sandbox, answer, out["problems"])


def test_a_launch_with_no_answer_file_keeps_its_verdict():
    rec = codex_record()
    i = rec["launch"]["argv"].index("--output-last-message")
    del rec["launch"]["argv"][i : i + 2]
    assert problems("codex", rec) == []


def test_the_canonical_launches_carry_only_names_and_folders_the_real_launches_carry():
    claude = claude_record()["launch"]["argv"]
    assert json.loads(claude[claude.index("--settings") + 1]) == {"env": {"CLAUDE_CODE_RETRY_WATCHDOG": "0"}}
    codex = codex_record()["launch"]["argv"]
    answer = codex[codex.index("--output-last-message") + 1]
    assert os.path.isabs(answer) and not answer.startswith(SANDBOX)
    for kind, record in BOTH:
        assert problems(kind, record()) == []

"""Round-3 checks that cross two modules: the dry run takes a lane's folder from the same checked id as collect,
the two finish-time patterns agree, and of Codex's errors only two notices of a dropped connection fail nothing:
the reconnecting notice, an event, and the notice that the connection came back over HTTPS, an item."""

from __future__ import annotations

import pytest
from test_audit import codex_record, run
from test_dryrun import GOOD, lanes, subfleet_id, write_attempt  # noqa: F401  (lanes is a fixture)

from cutoff import collect, dryrun, paths


def test_collect_and_the_dry_run_read_a_finish_time_by_one_pattern():
    assert (dryrun.TIMESTAMP.pattern, dryrun.TIMESTAMP.flags) == (collect.TIMESTAMP.pattern, collect.TIMESTAMP.flags)
    for value in ("2026-11-20T10:00:00Z", "2026-11-20T10:00:00.123+00:00", "2026-11-20 10:00:00", "MOCK", 5, None):
        assert dryrun.finish_time(value) == collect.timestamp(value)


JOB = subfleet_id("tcf-dryrun-opus")  # the job Subfleet makes for the family's first dry run


@pytest.mark.parametrize("attempt_id", ["MOCK-other/a1", "../MOCK-other/a1", f"{JOB}/../MOCK-other/a1", f"{JOB}/a1/..",
                                        "/MOCK-other/a1", f"{JOB}/a0", f"{JOB}/A1", JOB, "", 5, None, [f"{JOB}/a1"]])  # fmt: skip
def test_a_dry_run_reads_no_folder_but_its_own_jobs_lane(lanes, attempt_id):  # noqa: F811
    """An answering lane's id that names anything but `<job id>/a<n>` fails the dry run, and no other job's records
    stand in for its own: here another job's folder holds an answer that would pass."""
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    assert dryrun.read_meta("opus")["attempts"][0]["job_id"] == JOB
    write_attempt(paths.JOBS / "MOCK-other" / "a1", "opus", GOOD)
    shown = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": attempt_id}]}
    assert dryrun.main(family="opus", show=lambda job_id: shown) == 0
    att = dryrun.read_meta("opus")["attempts"][0]
    assert (att["state"], att["problems"]) == ("failed", [dryrun.JOB_RECORD])
    assert not (dryrun.folder() / "opus" / "a1").exists()  # nothing was copied


def test_a_dry_run_reads_its_own_jobs_lane(lanes):  # noqa: F811
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    write_attempt(paths.JOBS / JOB / "a1", "opus", GOOD)
    shown = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{JOB}/a1"}]}
    assert dryrun.main(family="opus", show=lambda job_id: shown) == 0
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "passed"


def problems(rec: dict) -> list[str]:
    out = run("codex", rec)
    assert out["passed"] == (not out["problems"])
    return out["problems"]


FALLBACK = "Falling back from WebSockets to HTTPS transport. workspace routing discovery timed out"
ITEM_PROBLEM = ["the context called tools or raised errors: 1 kind(s) of item beyond messages, reasoning and to-do notes"]


def with_item(item: dict, event: str = "item.completed") -> dict:
    rec = codex_record()
    rec["events"].insert(3, {"type": event, "item": item})
    return rec


@pytest.mark.parametrize("event", ["item.completed", "item.started", "item.updated"])
@pytest.mark.parametrize("message", [FALLBACK, "Falling back from WebSockets to HTTPS transport.",
                                     "Falling back from WebSockets to HTTPS transport. " + "x" * 199])  # fmt: skip
def test_codexs_notice_that_a_connection_came_back_over_https_fails_nothing(event, message):
    """Measured on real Codex lane streams: 489 of 3,070 hold this notice and 216 of those completed their turn."""
    assert problems(codex_record()) == []
    assert problems(with_item({"id": "item_1", "type": "error", "message": message}, event)) == []


@pytest.mark.parametrize("message", [
    "Codex is ignoring 1 unrecognized configuration setting. Check for typos or deprecated settings.",
    "MOCK",
    "",
    "falling back from websockets to https transport.",
    "Falling back from WebSockets to HTTPS transport",
    "MOCK Falling back from WebSockets to HTTPS transport. MOCK",
    "Falling back from WebSockets to HTTPS transport. MOCK\nCodex is ignoring 1 unrecognized configuration setting.",
    "Falling back from WebSockets to HTTPS transport. MOCK\rMOCK",
    "Falling back from WebSockets to HTTPS transport. " + "x" * 200,
    None,
    5,
    [FALLBACK],
    {"text": FALLBACK},
])  # fmt: skip
def test_every_other_error_item_still_fails_the_context(message):
    for event in ("item.completed", "item.started", "item.updated"):
        assert problems(with_item({"id": "item_1", "type": "error", "message": message}, event)) == ITEM_PROBLEM


@pytest.mark.parametrize("kind", ["command_execution", "web_search", "mcp_tool_call", "file_change", "collab_tool_call", "", None, 5])
def test_the_notices_words_excuse_no_other_kind_of_item(kind):
    assert problems(with_item({"id": "item_1", "type": kind, "message": FALLBACK})) == ITEM_PROBLEM


def test_the_notice_does_not_stand_in_for_a_completed_turn():
    rec = with_item({"id": "item_1", "type": "error", "message": FALLBACK})
    rec["events"] = [e for e in rec["events"] if e.get("type") != "turn.completed"]
    assert any(p.startswith("stream: ") for p in problems(rec))


RETRY_PROBLEM = "stream: {n} error event(s) beyond Codex's reconnecting notice"
AFTER = "stream: an event follows the turn's completion"
BEFORE = "stream: an event comes before the thread starts"


def with_events(*messages, at: int = 2) -> dict:
    rec = codex_record()
    rec["events"][at:at] = [{"type": "error", "message": m} for m in messages]
    return rec


@pytest.mark.parametrize("message", [
    "Reconnecting... 1/5",
    "Reconnecting... 5/5 (workspace routing discovery timed out)",
    "Reconnecting... waiting for network",
    "Reconnecting...",
    "Reconnecting... 2/5 (unexpected status 503 Service Unavailable: MOCK, url: https://MOCK.invalid/MOCK, request id: MOCK)",
    "Reconnecting..." + "x" * 500,
])  # fmt: skip
@pytest.mark.parametrize("at", range(6))
def test_codexs_reconnecting_notice_fails_nothing_wherever_it_stands_between_the_thread_and_the_completion(message, at):
    """Measured on real Codex lane streams: 526 of the 2,429 whose turn completed hold a top-level error event,
    3,864 events in all, and every one is this notice on one line; the longest runs 268 characters. Round 8: the
    turn's completion must be the stream's last event, so a notice after it (at 5) fails on that alone; and (wave 2)
    the thread's start must be the first, so a notice before it (at 0) fails on that alone."""
    assert problems(with_events(message, message, at=at)) == {0: [BEFORE], 5: [AFTER]}.get(at, [])


@pytest.mark.parametrize("message", [
    "MOCK",
    "",
    "Selected model is at capacity. Please try a different model.",
    "stream disconnected before completion: MOCK",
    "reconnecting... 1/5",
    "Reconnecting.. 1/5",
    "Reconnecting",
    "MOCK Reconnecting... 1/5",
    " Reconnecting... 1/5",
    "Reconnecting... 1/5\nMOCK",
    "Reconnecting... 1/5\rMOCK",
    "Reconnecting..." + "x" * 501,
    None,
    5,
    ["Reconnecting... 1/5"],
    {"text": "Reconnecting... 1/5"},
])  # fmt: skip
def test_every_other_top_level_error_fails_the_context_though_its_turn_completed(message):
    for at in range(6):
        expected = ([BEFORE] if at == 0 else []) + [RETRY_PROBLEM.format(n=1)] + ([AFTER] if at == 5 else [])
        assert problems(with_events(message, at=at)) == expected


def test_an_error_event_with_no_message_fails_and_each_one_counts():
    rec = codex_record()
    rec["events"][2:2] = [{"type": "error"}, {"type": "error", "message": "MOCK"}, {"type": "error", "message": "Reconnecting... 1/5"}]
    assert problems(rec) == [RETRY_PROBLEM.format(n=2)]


def test_the_reconnecting_words_excuse_no_item_and_the_items_notice_excuses_no_event():
    assert problems(with_item({"id": "item_1", "type": "error", "message": "Reconnecting... 1/5"})) == ITEM_PROBLEM
    assert problems(with_events(FALLBACK)) == [RETRY_PROBLEM.format(n=1)]


def test_the_reconnecting_notice_does_not_stand_in_for_a_completed_turn():
    rec = with_events("Reconnecting... 5/5")
    rec["events"] = [e for e in rec["events"] if e.get("type") != "turn.completed"]
    assert problems(rec) == ["stream: turns: 1 started, 0 completed, 0 failed, last turn.started"]

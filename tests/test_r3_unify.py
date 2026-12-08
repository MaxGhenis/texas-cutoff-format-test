"""Round-3 checks that cross two modules: the dry run takes a lane's folder from the same checked id as collect,
the two finish-time patterns agree, and Codex's transport notice is the one error item that fails nothing."""

from __future__ import annotations

import pytest
from test_audit import codex_record, run
from test_dryrun import GOOD, lanes, write_attempt  # noqa: F401  (lanes is a fixture)

from cutoff import collect, dryrun, paths


def test_collect_and_the_dry_run_read_a_finish_time_by_one_pattern():
    assert (dryrun.TIMESTAMP.pattern, dryrun.TIMESTAMP.flags) == (collect.TIMESTAMP.pattern, collect.TIMESTAMP.flags)
    for value in ("2026-11-20T10:00:00Z", "2026-11-20T10:00:00.123+00:00", "2026-11-20 10:00:00", "MOCK", 5, None):
        assert dryrun.finish_time(value) == collect.timestamp(value)


@pytest.mark.parametrize("attempt_id", ["MOCK-other/a1", "../MOCK-other/a1", "MOCK-1/../MOCK-other/a1", "MOCK-1/a1/..",
                                        "/MOCK-other/a1", "MOCK-1/a0", "MOCK-1/A1", "MOCK-1", "", 5, None, ["MOCK-1/a1"]])  # fmt: skip
def test_a_dry_run_reads_no_folder_but_its_own_jobs_lane(lanes, attempt_id):  # noqa: F811
    """An answering lane's id that names anything but `<job id>/a<n>` fails the dry run, and no other job's records
    stand in for its own: here another job's folder holds an answer that would pass."""
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    write_attempt(paths.JOBS / "MOCK-other" / "a1", "opus", GOOD)
    shown = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": attempt_id}]}
    assert dryrun.main(family="opus", show=lambda job_id: shown) == 0
    att = dryrun.read_meta("opus")["attempts"][0]
    assert (att["state"], att["problems"]) == ("failed", [dryrun.JOB_RECORD])
    assert not (dryrun.folder() / "opus" / "a1").exists()  # nothing was copied


def test_a_dry_run_reads_its_own_jobs_lane(lanes):  # noqa: F811
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    write_attempt(paths.JOBS / "MOCK-1" / "a1", "opus", GOOD)
    shown = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": "MOCK-1/a1"}]}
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

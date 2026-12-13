"""Fix run 8, wave 3 (records-c): a lane Subfleet can never launch counts as a run with no answer, and a finished
job whose lane rows do not read keeps its finish dates.

Both follow the wave 2 records verifier's replays (b3_loop.py, b4b5.py). Every test runs on MOCK records."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

import pytest
from test_dryrun import GOOD, dispatch_one, lanes, pass_dry_run, write_attempt  # noqa: F401  (lanes: a fixture)
from test_dryrun import lane_folder as write_lane

from cutoff import collect, dispatch, dryrun, paths, store

FINISHED_AT = "2026-11-20T11:30:00Z"


def unlaunched(job_id: str, job_state: str = "failed", lane_state: str = "failed", n: int = 2) -> dict:
    """What `subfleet runs show` gives for a job whose lanes Subfleet never launched (`daemon._unlaunched`): each
    row keeps its id and no start time, and the job ends `failed`, or `cancelled` with its rows `interrupted`."""
    return {"job": {"state": job_state, "finished_at": FINISHED_AT},
            "attempts": [{"attempt_id": f"{job_id}/a{k}", "state": lane_state, "started_at": None,
                          "outcome_class": "unknown", "outcome_detail": "MOCK: needs a shell"} for k in range(1, n + 1)]}  # fmt: skip


def test_a_dry_run_lane_that_never_launches_holds_the_model_after_three(lanes, capsys):
    for _ in range(8):
        dryrun.main(family="opus", show=unlaunched)
    states = [a["state"] for a in dryrun.read_meta("opus")["attempts"]]
    assert states == ["lost"] * dryrun.MAX_LOST
    assert len(lanes) == dryrun.MAX_LOST and dryrun.standing("opus") == "held"
    assert "holding opus" in capsys.readouterr().out


def test_a_cancelled_dry_run_that_never_launched_is_withdrawn_and_counts_for_nothing(lanes):
    cancelled = lambda job_id: unlaunched(job_id, "cancelled", "interrupted")  # noqa: E731
    for _ in range(4):
        dryrun.main(family="opus", show=cancelled)
    states = [a["state"] for a in dryrun.read_meta("opus")["attempts"]]
    assert states[:-1] == ["withdrawn"] * 3 and states[-1] == "submitted"
    assert dryrun.standing("opus") == "live"


@pytest.mark.parametrize("job_state, state", [("failed", "lost"), ("lost", "lost"), ("succeeded", "lost"),
                                              ("cancelled", "withdrawn"), ("canceled", "withdrawn")])  # fmt: skip
def test_only_a_cancelled_job_with_no_lane_started_is_withdrawn(lanes, monkeypatch, job_state, state):
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    monkeypatch.setattr(collect, "show", lambda job_id: unlaunched(job_id, job_state, n=1))
    collect.main()
    assert store.read_meta(row["context"])["attempts"][0]["state"] == state
    meta = dryrun.read_meta(fam)
    meta["attempts"].append({**meta["attempts"][-1], "attempt": 2, "state": "submitted", "job_id": "20261120-120000-tcf-dryrun-opus"})
    dryrun.write_meta(meta)
    dryrun.collect(fam, lambda job_id: unlaunched(job_id, job_state, n=1))
    assert dryrun.read_meta(fam)["attempts"][-1]["state"] == state


def test_a_context_lane_that_never_launches_holds_the_pilot(lanes, monkeypatch, capsys):
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:05:00Z")
    dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    monkeypatch.setattr(collect, "show", lambda job_id: unlaunched(job_id, n=1))
    for _ in range(6):
        collect.main()
        dispatch.main(family=fam, limit=1)
    states = [a["state"] for r in store.design_rows() for a in store.read_meta(r["context"])["attempts"]]
    assert states == ["lost"] * dispatch.PILOT_LOST
    assert "--pilot" in capsys.readouterr().out


def again_pass(fam: str, finished_at: str) -> tuple:
    """`cutoff dryrun --again` (send only), then collect a passing answer."""
    with redirect_stdout(io.StringIO()):
        job = dryrun.send(fam, again=True)
    write_attempt(paths.JOBS / job / "a1", fam, GOOD)
    info = {"job": {"state": "succeeded", "finished_at": finished_at},
            "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1", "started_at": "2026-11-20T00:00:00Z"}]}  # fmt: skip
    with redirect_stdout(io.StringIO()):
        dryrun.collect(fam, lambda job_id: info if job_id == job else None)
    last = dryrun.read_meta(fam)["attempts"][-1]
    return last["state"], dryrun.standing(fam), dryrun.launched_otherwise(fam, last)


BAD_ROWS = {
    "a state that is a list": lambda job: {"state": ["failed"], "attempt_id": f"{job}/a1"},
    "a state outside the ten": lambda job: {"state": "MOCK-paused", "attempt_id": f"{job}/a1", "started_at": "2026-11-20T11:00:00Z"},
    "a row that is text": lambda job: "MOCK",
}


@pytest.mark.parametrize("running_first", [False, True], ids=["finished", "running then finished"])
@pytest.mark.parametrize("bad", list(BAD_ROWS))
def test_a_finished_job_whose_lane_row_does_not_read_keeps_its_dates(lanes, monkeypatch, bad, running_first):
    """The attempt fails as malformed, keeps Subfleet's finish time and the time collection first saw the job
    finished, and so leaves no later dry run behind (B5)."""
    clock = ["2026-11-20T10:00:00Z"]
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:05:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    monkeypatch.setattr(store, "now", lambda: clock[0])
    job = att["job_id"]
    write_lane(fam, paths.JOBS / job / "a2", launch_changed=False)
    bad_row = BAD_ROWS[bad](job)
    shown = {}
    monkeypatch.setattr(collect, "show", lambda j: shown.get(j))
    if running_first:
        shown[job] = {"job": {"state": "running"},
                      "attempts": [bad_row, {"state": "running", "attempt_id": f"{job}/a2", "started_at": "2026-11-20T11:01:00Z"}]}  # fmt: skip
        clock[0] = "2026-11-20T11:10:00Z"
        collect.main()
        ctx = store.read_meta(row["context"])["attempts"][0]
        assert ctx["state"] == "submitted" and "first_seen_finished" not in ctx  # a running job decides nothing yet
    shown[job] = {"job": {"state": "succeeded", "finished_at": FINISHED_AT},
                  "attempts": [bad_row, {"state": "succeeded", "attempt_id": f"{job}/a2", "started_at": "2026-11-20T11:01:00Z"}]}  # fmt: skip
    clock[0] = "2026-11-20T12:00:00Z"
    collect.main()
    ctx = store.read_meta(row["context"])["attempts"][0]
    assert ctx["state"] == "failed" and ctx["problems"] == [collect.MALFORMED]
    assert (ctx["job_state"], ctx["finished_at"], ctx["first_seen_finished"]) == ("succeeded", FINISHED_AT, "2026-11-20T12:00:00Z")
    assert collect.UNREADABLE in ctx["lane_launch_shapes"]
    clock[0] = "2026-11-20T13:00:00Z"
    assert again_pass(fam, "2026-11-20T13:05:00Z") == ("passed", "passed", [])
    clock[0] = "2026-11-20T14:00:00Z"
    assert again_pass(fam, "2026-11-20T14:05:00Z") == ("passed", "passed", [])


def test_a_lane_in_a_new_state_while_its_job_runs_waits_and_is_judged_once_the_job_ends(lanes, monkeypatch):
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:05:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    job = att["job_id"]
    write_lane(fam, paths.JOBS / job / "a1", launch_changed=False)
    (paths.JOBS / job / "a1" / "prompt.sent.md").write_text(f"MOCK prompt {row['prompt']}\n")
    shown = {job: {"job": {"state": "running"},
                   "attempts": [{"state": "MOCK-new-state", "attempt_id": f"{job}/a1", "started_at": "2026-11-20T11:01:00Z"}]}}  # fmt: skip
    monkeypatch.setattr(collect, "show", lambda j: shown.get(j))
    collect.main()
    assert store.read_meta(row["context"])["attempts"][0]["state"] == "submitted"
    shown[job] = {"job": {"state": "succeeded", "finished_at": FINISHED_AT},
                  "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1", "started_at": "2026-11-20T11:01:00Z"}]}  # fmt: skip
    collect.main()
    ctx = store.read_meta(row["context"])["attempts"][0]
    assert ctx["state"] != "submitted" and collect.MALFORMED not in (ctx.get("problems") or [])
    assert ctx["finished_at"] == FINISHED_AT


@pytest.mark.parametrize("bad", list(BAD_ROWS))
def test_a_dry_run_waits_while_its_job_runs_and_keeps_its_dates_when_a_lane_row_does_not_read(lanes, bad):
    dryrun.main(family="opus", show=lambda job_id: None)
    job = dryrun.read_meta("opus")["attempts"][0]["job_id"]
    bad_row = BAD_ROWS[bad](job)
    dryrun.collect("opus", lambda j: {"job": {"state": "running"}, "attempts": [bad_row]})
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "submitted"
    dryrun.collect("opus", lambda j: {"job": {"state": "failed", "finished_at": FINISHED_AT}, "attempts": [bad_row]})
    att = dryrun.read_meta("opus")["attempts"][0]
    assert att["state"] == "failed" and att["problems"] == [dryrun.JOB_RECORD]
    assert att["job_state"] == "failed" and att["finished_at"] == FINISHED_AT and att.get("first_seen_finished")


def test_a_cancelled_job_whose_lane_started_is_lost_in_both_collectors(lanes, monkeypatch):
    """Withdrawn needs both: Subfleet cancelled the job, and no lane started it."""
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    job = att["job_id"]
    write_lane(fam, paths.JOBS / job / "a1", launch_changed=False)

    def show(job_id):
        return {"job": {"state": "cancelled", "finished_at": FINISHED_AT},
                "attempts": [{"attempt_id": f"{job_id}/a1", "state": "interrupted", "started_at": "2026-11-20T11:01:00Z"},
                             {"attempt_id": f"{job_id}/a2", "state": "interrupted", "started_at": None}]}  # fmt: skip

    monkeypatch.setattr(collect, "show", show)
    collect.main()
    assert store.read_meta(row["context"])["attempts"][0]["state"] == "lost"
    meta = dryrun.read_meta(fam)
    dry_job = "20261120-120000-tcf-dryrun-opus"
    write_lane(fam, paths.JOBS / dry_job / "a1", launch_changed=False)
    meta["attempts"].append({**meta["attempts"][-1], "attempt": 2, "state": "submitted", "job_id": dry_job})
    dryrun.write_meta(meta)
    dryrun.collect(fam, show)
    assert dryrun.read_meta(fam)["attempts"][-1]["state"] == "lost"

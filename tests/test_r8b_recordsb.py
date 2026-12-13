"""Fix run 8, wave 2, records-b: a lane row with no start time and no launch record never started, as Subfleet ends a
lane it never launched (B3); both collectors check lane rows before they ask whether the job finished (B4); a link in
the archive's manifest must come back with its target (B2); the answer table's attempt column takes only a count, and
an answer value in an older form keeps its rows out (B1); a template's counts take ASCII digits only (B1); no record
may hold an integer beyond a float's range (A3); and the allowlist holds the wordings that wave 2's audit and the
answer check write. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import csv
import json
import os

import pytest
from test_bookkeeping import GRID, registered_prompt  # noqa: F401  (a fixture)
from test_dryrun import dispatch_one, lanes, pass_dry_run  # noqa: F401  (lanes: a fixture)
from test_dryrun import lane_folder as write_lane
from test_r3_collect import JOB, copy_lane, fake, new_meta, ok, setup_archive, tick, verified
from test_r8_records import (
    KINDS,
    STUDY,
    _problem_strings,
    all_prompts,  # noqa: F401  (a fixture)
    an_answer_json,
    answering_job,
    final_with,
    kept_lane,
    lines,
    passed_attempt_with_answer,
)

from cutoff import audit, collect, dryrun, paths, public, store

STARTED = "2026-11-20T11:00:00Z"


def dry_run_submitted(job=JOB) -> None:
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": job, "signature": dryrun.signature("opus"),
                                                       "state": "submitted"}]})  # fmt: skip


def both(monkeypatch, registered_prompt, info) -> tuple[dict, dict]:  # noqa: F811
    """The attempt record each collector leaves after one tick on `info`: a study context's, then a dry run's."""
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    tick(meta)
    dry_run_submitted()
    dryrun.collect("opus", lambda job_id: info)
    return meta["attempts"][0], dryrun.read_meta("opus")["attempts"][0]


# ------------------------------------------------------------------- B3. a lane that never started


@pytest.mark.parametrize("state", ["failed", "interrupted"])
@pytest.mark.parametrize("folder", ["none", "no launch record"])
@pytest.mark.parametrize("start", ["null", "absent"])
def test_subfleets_unlaunched_lane_adds_no_launch_and_its_job_is_withdrawn(monkeypatch, registered_prompt, state, folder, start):
    """Subfleet ends a lane it never launched `failed` or `interrupted`, with its id set and `started_at` null
    (`daemon._unlaunched`). Before records-b both collectors made the job `lost`, which counts toward the loss limits."""
    if folder == "no launch record":
        (paths.JOBS / JOB / "a1").mkdir(parents=True)
        (paths.JOBS / JOB / "a1" / "prompt.sent.md").write_text("MOCK prompt\n")
    row = {"attempt_id": f"{JOB}/a1", "state": state, **({"started_at": None} if start == "null" else {})}
    study, dry = both(monkeypatch, registered_prompt, {"job": {"state": "cancelled"}, "attempts": [row]})
    assert study["state"] == "withdrawn" and study["lane_launch_shapes"] == []
    assert dry["state"] == "withdrawn"


@pytest.mark.parametrize("readable", [True, False])
def test_a_lane_with_no_start_time_whose_folder_holds_a_launch_record_counts_as_launched(lanes, monkeypatch, readable):  # noqa: F811
    """Fails closed: the launch record shows the lane launched, whatever the start time says."""
    fam = "opus"
    own = pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    folder = paths.JOBS / att["job_id"] / "a1"
    write_lane(fam, folder, launch_changed=False)
    if not readable:
        (folder / "launch.json").write_text("[1]")
    info = {"job": {"state": "failed", "finished_at": "2026-11-20T11:30:00Z"},
            "attempts": [{"attempt_id": f"{att['job_id']}/a1", "state": "failed", "started_at": None}]}  # fmt: skip
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    collect.main()
    done = store.read_meta(row["context"])["attempts"][0]
    assert done["state"] == "lost" and done["lane_launch_shapes"] == ([own] if readable else [collect.UNREADABLE])


@pytest.mark.parametrize("job_state, state", [("failed", "lost"), ("cancelled", "withdrawn")])
@pytest.mark.parametrize("row", [
    {"attempt_id": None, "state": "running"},
    {"attempt_id": None, "state": "failed"},
    {"state": "lost"},
    {"attempt_id": None, "state": "interrupted", "started_at": None},
])  # fmt: skip
def test_a_row_that_names_no_lane_and_keeps_no_start_time_never_started(monkeypatch, registered_prompt, row, job_state, state):
    """B3 widened: with no lane named there is no folder to look in, and no start time, so no lane started and the
    row adds no launch. Wave 1 made these `lost` with an unreadable launch. Records-c: the job is `withdrawn` only
    when Subfleet cancelled it; a job Subfleet ended `failed` with no lane launched is `lost`."""
    study, dry = both(monkeypatch, registered_prompt, {"job": {"state": job_state}, "attempts": [row]})
    assert study["state"] == state and study["lane_launch_shapes"] == []
    assert dry["state"] == state


@pytest.mark.parametrize("aid", ["../outside/a1", "20261114-000000-other/a1", f"{JOB}/b1"])
def test_a_row_whose_id_names_no_lane_of_the_job_still_fails_closed_with_no_start_time(monkeypatch, registered_prompt, aid):
    """Sibling: an id that names no lane of this job leaves no folder to look in, so the row counts as launched."""
    study, dry = both(monkeypatch, registered_prompt, {"job": {"state": "failed"}, "attempts": [{"attempt_id": aid, "state": "failed"}]})
    assert study["state"] == "lost" and study["lane_launch_shapes"] == [collect.UNREADABLE]
    assert dry["state"] == "lost"


def test_a_lane_whose_folder_cannot_be_read_counts_as_launched(monkeypatch, registered_prompt):
    """Fails closed: a folder that cannot be listed shows no absence of a launch record."""
    if os.geteuid() == 0:
        pytest.skip("root reads a folder of any mode")
    folder = paths.JOBS / JOB / "a1"
    folder.mkdir(parents=True)
    folder.chmod(0)
    try:
        study, dry = both(monkeypatch, registered_prompt, {"job": {"state": "failed"},
                                                           "attempts": [{"attempt_id": f"{JOB}/a1", "state": "failed"}]})  # fmt: skip
    finally:
        folder.chmod(0o700)
    assert study["state"] == "lost" and dry["state"] == "lost"


def test_a_lane_that_started_and_left_no_launch_record_is_still_lost(monkeypatch, registered_prompt):
    """Pin: a start time is a start, launch record or not."""
    row = {"attempt_id": f"{JOB}/a1", "state": "failed", "started_at": STARTED}
    study, dry = both(monkeypatch, registered_prompt, {"job": {"state": "failed"}, "attempts": [row]})
    assert study["state"] == "lost" and study["lane_launch_shapes"] == [] and dry["state"] == "lost"


# ------------------------------------------- B4 (records-c). lane rows read once the job has finished


BAD_LANES = [
    [{"attempt_id": f"{JOB}/a1", "state": "MOCK"}],  # wave 1's replay: the study waited, the dry run failed
    [{"attempt_id": 1, "state": "running"}],
    [{"attempt_id": f"{JOB}/a1", "state": ["running"]}],
    {"a1": {}},  # the lane rows as a whole, not one row
]


@pytest.mark.parametrize("lanes_", BAD_LANES)
def test_a_running_job_whose_lane_rows_do_not_read_waits_in_both_collectors(monkeypatch, registered_prompt, lanes_):
    """Records-c amends wave 2's B4: both collectors read the lane rows at the same point, once the job has
    finished, so a running job decides nothing in either."""
    study, dry = both(monkeypatch, registered_prompt, {"job": {"state": "running"}, "attempts": lanes_})
    assert study["state"] == "submitted" and dry["state"] == "submitted"
    assert "first_seen_finished" not in study and "first_seen_finished" not in dry


@pytest.mark.parametrize("lanes_", BAD_LANES)
def test_a_finished_job_whose_lane_rows_do_not_read_fails_in_both_collectors_and_keeps_its_dates(monkeypatch, registered_prompt, lanes_):
    info = {"job": {"state": "failed", "finished_at": "2026-11-20T11:30:00Z"}, "attempts": lanes_}
    study, dry = both(monkeypatch, registered_prompt, info)
    assert study["state"] == "failed" and study["problems"] == [collect.MALFORMED]
    assert study["lane_launch_shapes"][-1] == collect.UNREADABLE  # as wave 1 recorded for an ended job's rows
    assert dry["state"] == "failed" and dry["problems"] == [dryrun.JOB_RECORD]
    for att in (study, dry):
        assert att["job_state"] == "failed" and att["finished_at"] == "2026-11-20T11:30:00Z" and att["first_seen_finished"]


def test_a_running_job_with_well_formed_lane_rows_waits_in_both_collectors(monkeypatch, registered_prompt):
    info = {"job": {"state": "running"}, "attempts": [{"attempt_id": f"{JOB}/a1", "state": "running", "started_at": STARTED}]}
    study, dry = both(monkeypatch, registered_prompt, info)
    assert study["state"] == "submitted" and dry["state"] == "submitted"


# --------------------------------------------------------------- B2. a link comes back with its target


def with_link(target: str, kept_target: str = "MOCK-target-A"):
    """An archived job whose manifest lists one link in lane a1, pointing at `kept_target`, and a restore that brings
    every file back whole and the link back pointing at `target`."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "manifest.json"
    m = json.loads(path.read_text())
    m["trees"]["job"]["entries"].append({"p": "a1/MOCK-link", "sig": {"t": "l"}, "link": kept_target})
    path.write_text(json.dumps(m))

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        os.symlink(target, folder / "a1" / "MOCK-link")
        return ok()

    return restore


def test_a_restore_that_points_a_link_elsewhere_holds(monkeypatch, registered_prompt, capsys):
    calls = fake(monkeypatch, with_link("MOCK-target-B"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [JOB] and not verified()
    assert meta["attempts"][0]["state"] == "submitted" and lines(capsys) == [collect.HOLD_STOPPED.format(JOB)]


def test_a_restore_that_brings_a_link_back_with_its_target_counts(monkeypatch, registered_prompt):
    calls = fake(monkeypatch, with_link("MOCK-target-A"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and calls == [JOB] and verified() and meta["attempts"][0]["state"] == "passed"


def test_a_verified_jobs_link_pointed_elsewhere_later_holds(monkeypatch, registered_prompt, capsys):
    """Sibling: the same check guards a verified job on every later read (`restored`)."""
    calls = fake(monkeypatch, with_link("MOCK-target-A"))
    assert tick(new_meta(registered_prompt)) == [True] and verified()
    link = paths.JOBS / JOB / "a1" / "MOCK-link"
    link.unlink()
    os.symlink("MOCK-target-B", link)
    lines(capsys)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [JOB] and meta["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_CHANGED.format(JOB)]


def test_a_manifest_link_with_no_target_holds(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "manifest.json"
    m = json.loads(path.read_text())
    m["trees"]["job"]["entries"].append({"p": "a1/MOCK-link", "sig": {"t": "l"}})
    path.write_text(json.dumps(m))

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        os.symlink("MOCK-target-A", folder / "a1" / "MOCK-link")
        return ok()

    fake(monkeypatch, restore)
    assert tick(new_meta(registered_prompt)) == [False] and not verified()


# ------------------------------------------------------------ B1. the answer table takes only the package's


def test_an_older_attempt_number_stays_out_of_the_answer_table():
    """The verifier's replay: attempts.csv hid a legacy attempt's text, and answers.csv copied it."""
    rec = an_answer_json()
    folder = store.contexts_dir() / GRID["context"] / "aQQATTEMPTSENT"
    folder.mkdir(parents=True)
    (folder / "answer.json").write_text(json.dumps(rec))
    store.write_meta({"context": GRID["context"], "attempts": [{"attempt": "QQATTEMPTSENT", "job_id": JOB, "state": "passed"}]})
    collect.write_tables()
    for name in ("answers.csv", "attempts.csv"):
        assert "QQATTEMPTSENT" not in (paths.OUTPUTS / name).read_text(), name
    with (paths.OUTPUTS / "answers.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert rows and {r["attempt"] for r in rows} == {public.OLDER}


def numeric_cells(name: str = "answers.csv") -> list[str]:
    with (paths.OUTPUTS / name).open() as f:
        return [r[c] for r in csv.DictReader(f) for c in ("value", *collect.QUANTILE_KEYS) if r[c] != ""]


@pytest.mark.parametrize("question, value", [
    ("ercot_pause_lifted", "QQVALSENT"),
    ("special_session_data_centers", True),
    ("senate_dem_share", [40.0, 45.0, "QQVALSENT", 55.0, 60.0]),
    ("senate_dem_share", [40.0, 45.0, 50.0]),
    ("senate_dem_share", 50.0),
])  # fmt: skip
def test_an_older_answer_value_keeps_its_attempts_rows_out_and_says_so(capsys, question, value):
    """No word in a numeric column: the analysis reads every value as a number."""
    rec = an_answer_json()
    key = next(iter(rec["values"][question]))
    rec["values"][question][key] = value
    passed_attempt_with_answer(json.dumps(rec))
    assert collect.write_tables() == (0, 1)
    assert lines(capsys) == [collect.ANSWER_UNREAD.format(GRID["context"], 1)]
    assert "QQVALSENT" not in (paths.OUTPUTS / "answers.csv").read_text()


def test_a_whole_answer_beside_an_older_one_keeps_every_numeric_cell_a_number(capsys):
    """Sibling: another context's whole answer still publishes, and no cell of a numeric column is a word."""
    rec = an_answer_json()
    passed_attempt_with_answer(json.dumps(rec))
    other = next(r for r in store.design_rows() if r["context"] != GRID["context"] and r["arm"] == GRID["arm"]
                 and r["cell"] == GRID["cell"])  # fmt: skip
    folder = store.contexts_dir() / other["context"] / "a1"
    folder.mkdir(parents=True)
    bad = an_answer_json()
    bad["values"]["ercot_pause_lifted"][next(iter(bad["values"]["ercot_pause_lifted"]))] = "MOCK"
    (folder / "answer.json").write_text(json.dumps(bad))
    store.write_meta({"context": other["context"], "attempts": [{"attempt": 1, "job_id": JOB, "state": "passed"}]})
    n_answers, _ = collect.write_tables()
    cells = numeric_cells()
    assert n_answers > 0 and cells and all(float(c) == float(c) for c in cells)  # every one reads as a number
    assert lines(capsys) == [collect.ANSWER_UNREAD.format(other["context"], 1)]


@pytest.mark.parametrize("text", [
    "stream: ٣٤٥ init events",  # Arabic-Indic digits
    "stream: １２ init events",  # fullwidth digits
    "the context called १ tool(s)",  # Devanagari
    "answer: forecaster.notes: must be text, got a string of ٣ characters",
    "answer: the answer's JSON does not parse at line ١, column 2",
])  # fmt: skip
def test_a_count_in_digits_other_than_ascii_is_no_problem_the_package_writes(text):
    assert public.problem(text) == public.OLDER


def test_the_same_problems_in_ascii_digits_pass():
    for text in ("stream: 345 init events", "the context called 1 tool(s)",
                 "answer: forecaster.notes: must be text, got a string of 3 characters",
                 "answer: the answer's JSON does not parse at line 1, column 2"):  # fmt: skip
        assert public.problem(text) == text


# -------------------------------------------------------------- A3. an integer beyond a float's range


BIG = "1" + "0" * 400


@pytest.mark.parametrize("text", [f'{{"a": {BIG}}}', f'{{"a": [{{"b": -{BIG}}}]}}', "2" + "0" * 308, f"[{'9' * 309}]"])
def test_an_integer_beyond_a_floats_range_does_not_read(text):
    with pytest.raises(ValueError):
        collect.loads(text)
    assert collect._object(text.encode()) is None


def test_an_integer_inside_a_floats_range_reads():
    assert collect.loads("1" + "0" * 308) == 10**308 and collect.loads('{"a": -7}') == {"a": -7}


@pytest.mark.parametrize("where", ["value", "quantile"])
def test_an_integer_beyond_a_floats_range_in_an_answer_never_stops_the_tables(capsys, where):
    """The verifier's replay: such a value raised OverflowError out of write_tables, which stops `collect`."""
    rec = an_answer_json()
    q = "ercot_pause_lifted" if where == "value" else "senate_dem_share"
    key = next(iter(rec["values"][q]))
    if where == "value":
        rec["values"][q][key] = "QQBIGQQ"
    else:
        rec["values"][q][key][2] = "QQBIGQQ"
    passed_attempt_with_answer(json.dumps(rec).replace('"QQBIGQQ"', BIG))
    assert collect.write_tables() == (0, 1)
    assert lines(capsys) == [collect.ANSWER_UNREAD.format(GRID["context"], 1)]


@pytest.mark.parametrize("kind, family", KINDS)
def test_a_kept_launch_record_holding_an_integer_beyond_a_floats_range_fails_both_judges(all_prompts, kind, family):  # noqa: F811
    """Sibling: the judges read every kept record through the same decoder."""
    row = STUDY[family]
    folder = (store.contexts_dir() / row["context"] / "a1") if kind == "study" else (dryrun.folder() / family / "a1")
    from test_bookkeeping import mock_prompt

    kept_lane(folder, family, final_with(kind, "MOCK note"), mock_prompt(row["prompt"]) if kind == "study" else dryrun.PROMPT)
    launch = json.loads((folder / "launch.json").read_text())
    (folder / "launch.json").write_text(json.dumps({**launch, "MOCK": "QQBIGQQ"}).replace('"QQBIGQQ"', BIG))
    rec = collect.judge(row, folder) if kind == "study" else dryrun.judge(family, folder)
    assert rec["state"] == "failed" and collect.RECORD_PROBLEM.format("launch.json") in rec["problems"], rec["problems"]


# ------------------------------------------------------------ the allowlist: wave 2's wordings


NEW = [
    "stream: an assistant, user, result or stream event before init",
    "stream: the result does not give 1 as its number of turns",
    "stream: the result is not the last event",
    "stream: 2 user event(s)",
    "stream: assistant messages carry more than one message id",
    "stream: an event comes before the thread starts",
    "stream: a turn starts before the thread",
    "stream: an event follows the turn's completion",
    "answer: the answer's JSON holds NaN or an infinite number, 3 time(s)",
]
# Wave 1's two wordings that audit-b replaces.
REPLACED = {"stream: an assistant, user or result event before init", "stream: the result counts a number of turns other than 1"}


@pytest.mark.parametrize("text", NEW)
def test_each_problem_wave_2_writes_passes_the_allowlist(text):
    assert public.problem(text) == text


@pytest.mark.parametrize("text", sorted(REPLACED))
def test_wave_1s_two_replaced_wordings_are_older_text(text):
    assert public.problem(text) == public.OLDER


def test_the_audit_writes_no_problem_outside_the_allowlist_but_wave_1s_two_replaced_wordings():
    """Until audit-b merges, the audit on this branch still writes wave 1's two wordings; nothing else may drift."""
    sites, reasons = _problem_strings(audit)
    known = public.skeletons()
    assert sites - known["problems"] <= REPLACED and reasons - known["reasons"] == set()


def test_a_dry_run_record_with_a_new_wording_publishes_it():
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "state": "failed", "signature": "0" * 64, "job_id": "MOCK",
                                                       "problems": [NEW[3], NEW[-1], sorted(REPLACED)[0]]}]})  # fmt: skip
    dryrun.write_public()
    shown = json.loads((paths.OUTPUTS / "dryrun.json").read_text())["opus"]["attempts"][0]["problems"]
    assert shown == [NEW[3], NEW[-1], public.OLDER]


def test_a_whole_answer_publishes_its_rows(capsys):
    """Control: a whole answer of the current form publishes its rows, every numeric cell a number."""
    passed_attempt_with_answer(json.dumps(an_answer_json()))
    n_answers, n_attempts = collect.write_tables()
    assert n_answers > 0 and n_attempts == 1 and lines(capsys) == []
    assert all(float(c) == float(c) for c in numeric_cells())


def test_a_clean_lane_beside_one_subfleet_never_launched_passes(monkeypatch, registered_prompt):
    """Control for B3 and B4: a clean answering lane beside one Subfleet never launched passes, with one shape."""
    kept = setup_archive([])
    info = answering_job(kept, [{"attempt_id": f"{JOB}/a1", "state": "failed", "started_at": None}])
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed"
    assert len(meta["attempts"][0]["lane_launch_shapes"]) == 1

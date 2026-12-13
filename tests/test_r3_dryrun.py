"""Round 3 of the dry-run gate: the dry-run answer parser, malformed records, holds that outlast a policy edit,
drift that no current dry run tried, Subfleet's policy read once per dispatch, and the job id dispatch keeps.
Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import json
import re
import subprocess
from types import SimpleNamespace

import pytest
from test_dryrun import BOUND, GOOD, dispatch_one, lane_folder, meta, pass_dry_run, subfleet_id, write_attempt, write_policy

from cutoff import audit, collect, design, dispatch, dryrun, paths, response, store

POLICY = {"models": {"sol61": {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra"},
                     "opus": {"provider": "claude", "id": "claude-opus-5-5"}},
          "env": {"pass": ["PATH"]}}  # fmt: skip


@pytest.fixture
def subfleet(monkeypatch):
    """A registration that stands, Subfleet's policy (`POLICY`), and a Subfleet that accepts every run, naming each job
    as Subfleet does."""
    monkeypatch.setattr(dispatch, "registration_problems", lambda: [])
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    write_policy(POLICY)  # so a dry run sent here is bound (fix run 8, C1)
    sent = []

    def fake_run(cmd, **kwargs):
        sent.append(cmd)
        out = json.dumps({"job": {"job_id": subfleet_id(cmd[cmd.index("-n") + 1])}}) + "\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return sent


def done(job: str, finished_at="2026-11-20T10:00:00Z") -> dict:
    return {"job": {"state": "succeeded", "finished_at": finished_at}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}


def collect_dry_run(fam: str, final: str = GOOD, mutate=None, info=None) -> list[dict]:
    """Send one MOCK dry run, give its job the records `final` and `mutate` make, and collect it through `cutoff
    dryrun`; returns the family's dry runs afterwards."""
    assert dryrun.main(family=fam, show=lambda job_id: None) == 0
    job = dryrun.read_meta(fam)["attempts"][-1]["job_id"]
    src = paths.JOBS / job / "a1"
    write_attempt(src, fam, final)
    if mutate:
        mutate(src)
    shown = info(job) if info else done(job)
    assert dryrun.main(family=fam, show=lambda job_id: shown if job_id == job else None) == 0
    return dryrun.read_meta(fam)["attempts"]


# ----------------------------------------------------------------------------- 1. the dry-run answer parser


def test_a_repeated_prior_context_fails_the_dry_run_instead_of_skipping_the_reading():
    """verify-dupjson: a plain parser kept the last of two `prior_context` members, so "none" hid the first."""
    final = '```json\n{"product": 391, "prior_context": "MOCK: I recall the result", "prior_context": "none"}\n```'
    problems, prior = dryrun.answer_problems(final)
    assert prior is None and problems and all(p.startswith("answer: ") for p in problems)
    assert any("twice" in p for p in problems) and not any("MOCK" in p for p in problems)
    folder = paths.PRIVATE / "MOCK" / "opus"
    write_attempt(folder, "opus", final)
    assert dryrun.judge("opus", folder)["state"] == "failed"


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_deeply_nested_dry_run_answer_fails_it_and_the_tick_goes_on(subfleet, family):
    """verify-dupjson, verify-malformed: a 100,000-deep answer raised RecursionError out of `cutoff dryrun`."""
    deep = "[" * 100_000 + "]" * 100_000
    final = f'```json\n{{"product": 391, "prior_context": "none", "x": {deep}}}\n```'
    problems, prior = dryrun.answer_problems(final)
    assert prior is None and len(problems) == 1 and "deeper" in problems[0] and problems[0].startswith("answer: ")
    atts = collect_dry_run(family, final)
    assert atts[0]["state"] == "failed" and atts[0]["problems"] == problems
    assert [a["state"] for a in atts] == ["failed", "submitted"]  # the same tick sent the next dry run


def test_a_recursion_error_in_the_parser_becomes_a_fixed_problem(monkeypatch):
    def deep(text):
        raise RecursionError("MOCK: maximum recursion depth exceeded")

    monkeypatch.setattr(response, "_decode", deep)
    problems, prior = dryrun.answer_problems(GOOD)
    assert prior is None and problems == ["answer: the answer's JSON nests too deeply to read"]


def test_a_clean_answer_still_reads_through_the_study_parser():
    assert dryrun.answer_problems(GOOD) == ([], "none")
    # fix-7 D1: a trailing comma gets the repair a context's answer gets (it failed the dry run before)
    assert dryrun.answer_problems('```json\n{"product": 391, "prior_context": "none",}\n```') == ([], "none")


# ----------------------------------------------------------------------------- 2. malformed records


def _launch(src, text: bytes) -> None:
    (src / "launch.json").write_bytes(text)


def _fin(src, text: bytes) -> None:
    (src / "finalization.json").write_bytes(text)


def _surrogate(src) -> None:
    """The provider's own final text ends in a lone surrogate, which no file can hold as UTF-8."""
    text = (src / "stream.jsonl").read_text()
    assert '\\n```"' in text
    (src / "stream.jsonl").write_text(text.replace('\\n```"', '\\n```\\ud800"'))


DEEP = b"[" * 100_000 + b"]" * 100_000
LAUNCH = "records: launch.json does not read as a JSON object"
FIN = "records: finalization.json does not read as a JSON object"
JOB = "records: Subfleet's job record does not have the expected form"
MALFORMED = {
    "launch.json is a list": (lambda s: _launch(s, b'["MOCK"]'), None, LAUNCH),
    "launch.json is cut short": (lambda s: _launch(s, b'{"argv": ["claude", "-p"'), None, LAUNCH),
    "launch.json is not UTF-8": (lambda s: _launch(s, b'{"argv": ["\xff"]}'), None, LAUNCH),
    "launch.json nests 100,000 deep": (lambda s: _launch(s, DEEP), None, LAUNCH),
    "launch.json's arguments hold a number": (lambda s: _launch(s, b'{"argv": ["claude", "-p", 5], "cwd": "/MOCK"}'), None, None),
    "launch.json's arguments are a string": (lambda s: _launch(s, b'{"argv": "MOCK", "cwd": 5, "env_remove": "MOCK"}'), None, None),
    "launch.json's arguments are a number": (lambda s: _launch(s, b'{"argv": 5}'), None, None),
    "finalization.json is a list": (lambda s: _fin(s, b"[1]"), None, FIN),
    "finalization.json is cut short": (lambda s: _fin(s, b'{"attestation": {"status"'), None, FIN),
    "finalization.json nests 100,000 deep": (lambda s: _fin(s, DEEP), None, FIN),
    "the attestation is a string": (lambda s: _fin(s, b'{"attestation": "MOCK", "outcome": "MOCK"}'), None, None),
    "the stream holds a byte that is not UTF-8": (lambda s: (s / "stream.jsonl").write_bytes(b'{"type": "\xff"}\n'), None, None),
    "a stream line nests 100,000 deep": (lambda s: (s / "stream.jsonl").write_bytes(DEEP + b"\n"), None, None),
    "the show is a list": (None, lambda job: [done(job)], JOB),
    "the job row is a list": (None, lambda job: {**done(job), "job": ["MOCK"]}, JOB),
    "the job's state is a list": (None, lambda job: {**done(job), "job": {"state": ["succeeded"]}}, JOB),
    "the attempt rows are an object": (None, lambda job: {**done(job), "attempts": {"MOCK": 1}}, JOB),
    "an attempt row is a string": (None, lambda job: {**done(job), "attempts": ["MOCK"]}, JOB),
    "an attempt id is a number": (None, lambda job: {**done(job), "attempts": [{"state": "succeeded", "attempt_id": 5}]}, JOB),
    "an answering attempt has no id": (None, lambda job: {**done(job), "attempts": [{"state": "succeeded"}]}, JOB),
}


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_final_text_that_ends_in_a_lone_surrogate_is_judged_and_written_out(subfleet, family):
    """fix-7 D8: judge writes final.md as collect does, so this record no longer fails the dry run unread."""
    atts = collect_dry_run(family, mutate=_surrogate)
    assert atts[0]["state"] == "passed", atts[0]["problems"]
    assert (dryrun.folder() / family / "a1" / "final.md").read_text().endswith("```\\ud800")


@pytest.mark.parametrize("case", list(MALFORMED))
@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_malformed_record_fails_the_dry_run_and_the_tick_goes_on(subfleet, family, case):
    """verify-malformed: each of these raised out of `cutoff dryrun`, left the attempt submitted and stopped every tick."""
    mutate, info, problem = MALFORMED[case]
    atts = collect_dry_run(family, mutate=mutate, info=info)
    assert atts[0]["state"] == "failed", atts[0]
    if problem:
        assert problem in atts[0]["problems"]
    assert all(p.startswith(("records: ", "launch: ", "stream: ", "finalization: ", "answer: ", "the ")) for p in atts[0]["problems"])
    assert [a["state"] for a in atts] == ["failed", "submitted"]  # the same tick sent the next dry run
    public = (paths.OUTPUTS / "dryrun.json").read_text()
    assert json.loads(public)[family]["attempts"][0]["state"] == "failed" and "MOCK" not in public
    assert dryrun.main(family=family, show=lambda job_id: None) == 0  # and the next tick reads the kept records again
    assert [a["state"] for a in dryrun.read_meta(family)["attempts"]] == ["failed", "submitted"]


def test_a_codex_item_of_the_wrong_type_fails_the_dry_run_and_the_tick_goes_on(subfleet):
    """verify-malformed: a Codex item whose type is a list raised TypeError out of `cutoff dryrun`."""
    def item(src):
        with (src / "stream.jsonl").open("a") as f:
            f.write(json.dumps({"type": "item.completed", "item": {"type": ["MOCK"]}}) + "\n")

    atts = collect_dry_run("sol", mutate=item)
    assert [a["state"] for a in atts] == ["failed", "submitted"]
    assert "MOCK" not in (paths.OUTPUTS / "dryrun.json").read_text()


@pytest.mark.parametrize(
    "finished_at, kept",
    [
        ("2026-11-20T10:00:00Z", True),
        ("2026-11-20T10:00:00.123456789+05:00", True),
        ("2026-11-20T10:00:00-23:59", True),
        ("MOCK-time", False),
        ("2026-11-20T10:00:00Z ACCT-4532-0151-1283-0366 /Users/MOCK-private/evidence/MOCKfile.md", False),
        ("2026-11-20T10:00:00Z\n", False),
        ("2026-11-20 10:00:00Z", False),
        ("2026-11-20T10:00:00", False),
        ("٢٠٢٦-11-20T10:00:00Z", False),  # Arabic-Indic digits read as \d without re.ASCII
        (1763632800, False),
        ({"t": "2026-11-20T10:00:00Z"}, False),
        (None, False),
    ],
)
def test_a_dry_run_keeps_subfleets_finish_time_only_when_it_reads_as_one(subfleet, finished_at, kept):
    """verify-publictext: Subfleet's finished_at went to outputs/dryrun.json exactly as given."""
    atts = collect_dry_run("sol", info=lambda job: done(job, finished_at))
    assert atts[0]["state"] == "passed" and atts[0]["finished_at"] == (finished_at if kept else None)
    assert json.loads((paths.OUTPUTS / "dryrun.json").read_text())["sol"]["attempts"][0]["finished_at"] == atts[0]["finished_at"]
    assert "ACCT" not in (paths.OUTPUTS / "dryrun.json").read_text()


def test_a_finish_time_longer_than_forty_characters_is_dropped(monkeypatch):
    monkeypatch.setattr(dryrun, "TIMESTAMP", re.compile(r".*", re.ASCII))  # only the length rule left
    assert dryrun.finish_time("2026-11-20T10:00:00Z" + "0" * 21) is None
    assert dryrun.finish_time("2026-11-20T10:00:00Z") == "2026-11-20T10:00:00Z"


def test_the_dry_run_meta_is_written_whole_or_not_at_all(monkeypatch):
    """verify-malformed P3: a write cut short left dryrun/<family>.json truncated, and every later tick raised."""
    written = []
    real = store.write_atomic
    monkeypatch.setattr(store, "write_atomic", lambda path, text: written.append(path) or real(path, text))
    dryrun.write_meta(meta("opus", "failed"))
    assert written == [dryrun.folder() / "opus.json"] and dryrun.read_meta("opus")["attempts"][0]["state"] == "failed"


@pytest.mark.parametrize("job_id", [5, 5.5, True, ["20261207-120000-MOCK"], {"id": "20261207-120000-MOCK"}])
def test_a_dry_run_job_id_of_the_wrong_json_type_counts_as_a_refusal(monkeypatch, capsys, job_id):
    """`show` takes the id as a command's argument, so one that is not text raised on every later tick."""
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"job": {"job_id": job_id}}) + "\n", stderr=""))  # fmt: skip
    assert dryrun.main(family="sol", show=lambda job_id: None) == 0
    assert dryrun.read_meta("sol")["attempts"] == [] and dryrun.standing("sol") == "due"
    assert "refusing to record the sol dry run" in capsys.readouterr().out  # fix-7 D5: one fixed line, no id


def test_a_deeply_nested_line_of_subfleets_output_reads_as_no_json(monkeypatch):
    """`subfleet run` answers on standard output; a line nested 100,000 deep raised RecursionError out of the tick."""
    write_policy(POLICY)  # so the dry run is bound and its pass clears the context (fix run 8, C1)
    monkeypatch.setattr(dispatch, "registration_problems", lambda: [])
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    out = lambda cmd: DEEP.decode() + "\n" + json.dumps({"job_id": subfleet_id(cmd[cmd.index("-n") + 1])}) + "\n"  # noqa: E731
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=out(cmd), stderr=""))
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    assert dryrun.read_meta("opus")["attempts"][0]["job_id"] == subfleet_id("tcf-dryrun-opus")
    m = dryrun.read_meta("opus")
    m["attempts"][0].update(state="passed", launch_shape="MOCK-tried")
    dryrun.write_meta(m)
    row, att = dispatch_one("opus", monkeypatch, "2026-11-20T11:00:00Z")
    assert att["job_id"] == subfleet_id(row["name"])


@pytest.mark.parametrize("error", [TypeError, AttributeError, KeyError, ValueError, RecursionError])
def test_a_kept_launch_record_that_does_not_read_as_a_launch_has_no_shape(monkeypatch, error):
    """`write_public` asks every dry run's shape on every tick, so a kept record must never raise there."""
    folder = dryrun.folder() / "opus" / "a1"
    write_attempt(folder, "opus", GOOD)
    assert dryrun.shape("opus", {"attempt": 1}) == audit.launch_shape(json.loads((folder / "launch.json").read_text()))

    def raises(launch):
        raise error("MOCK")

    monkeypatch.setattr(audit, "launch_shape", raises)
    assert dryrun.shape("opus", {"attempt": 1}) is None
    assert dryrun.shape("opus", {"attempt": 2}) is None  # no record kept


SENTINEL = "ACCT-4532-0151-1283-0366 /Users/MOCK-private/evidence/MOCKfile.md"


@pytest.mark.parametrize("job, state", [(subfleet_id("tcf-dryrun-opus"), "passed"), (f"20261207-120000-tcf {SENTINEL}", "failed")])
def test_nothing_subfleet_supplies_reaches_the_public_dry_run_record_unchecked(monkeypatch, capsys, job, state):
    """verify-publictext, end to end: Subfleet names the job, its state, its finish time and its lane; the public
    record shows a job state Subfleet ends a job in, a finish time that reads as one, and no id at all. A job id
    other than Subfleet's for the dry run's name is never kept (fix-7 D5); one that an earlier version kept, and
    that is no plain folder name, names no lane folder, so that dry run fails and nothing is read for it."""
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"job_id": job}) + "\n", stderr=""))  # fmt: skip
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    if state == "failed":
        out = capsys.readouterr().out
        assert dryrun.read_meta("opus")["attempts"] == [] and "ACCT" not in out and "MOCK" not in out
        dryrun.write_meta(meta("opus", "submitted", job_id=job, dispatched_at="2026-11-20T09:00:00Z"))  # as kept before
    write_attempt(paths.JOBS / subfleet_id("tcf-dryrun-opus") / "a1", "opus", GOOD)
    shown = {"job": {"state": "succeeded", "finished_at": f"2026-11-20T10:00:00Z {SENTINEL}", "job_id": job, "note": SENTINEL},
             "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1", "lane_id": SENTINEL, "error": SENTINEL}]}  # fmt: skip
    assert dryrun.main(family="opus", show=lambda job_id: shown) == 0
    att = dryrun.read_meta("opus")["attempts"][0]
    passed = state == "passed"
    # Records-c: the failed dry run still dates its job, as its lane rows are read once the job has finished.
    assert (att["state"], att.get("job_state"), att.get("finished_at")) == (state, "succeeded", None)
    assert passed or att["problems"] == [dryrun.JOB_RECORD]
    public = (paths.OUTPUTS / "dryrun.json").read_text()
    assert "ACCT" not in public and "MOCK" not in public and "20261207" not in public
    shown_att = json.loads(public)["opus"]["attempts"][0]
    assert (shown_att["job_state"], shown_att["finished_at"]) == ("succeeded", None)
    assert shown_att["model_served"] == (audit.CLAUDE_MODEL if passed else None)


@pytest.mark.parametrize(
    "field, value, shown",
    [
        ("job_state", "succeeded", "succeeded"),
        ("job_state", "cancelled", "cancelled"),
        ("job_state", f"succeeded {SENTINEL}", None),
        ("job_state", ["succeeded"], None),
        ("job_state", {"MOCK": 1}, None),
        ("finished_at", "2026-11-20T10:00:00Z", "2026-11-20T10:00:00Z"),
        ("finished_at", f"2026-11-20T10:00:00Z {SENTINEL}", None),
        ("finished_at", ["2026-11-20T10:00:00Z"], None),
        ("model_served", audit.CLAUDE_MODEL, audit.CLAUDE_MODEL),
        ("model_served", audit.CODEX_MODEL, audit.CODEX_MODEL),
        ("model_served", f"{audit.CLAUDE_MODEL} {SENTINEL}", None),
        ("model_served", [audit.CLAUDE_MODEL], None),
    ],
)
def test_a_record_stored_unchecked_is_checked_again_before_it_is_published(field, value, shown):
    """A dry run that an earlier version of this package collected can hold Subfleet's or a provider's text as given."""
    m = meta("sol", "passed", launch_shape="MOCK-tried", job_id=f"20261207-120000-{SENTINEL}", lane_id=SENTINEL)
    m["attempts"][0][field] = value
    dryrun.write_meta(m)
    dryrun.write_public()
    public = (paths.OUTPUTS / "dryrun.json").read_text()
    assert json.loads(public)["sol"]["attempts"][0][field] == shown
    assert "ACCT" not in public and "MOCK-private" not in public
    assert list(json.loads(public)["sol"]["attempts"][0])[:3] == ["current", "launch_shape", "contexts_launched_otherwise"]


# ----------------------------------------------------------------------------- 3. a hold outlasts any change of the launch


def _drifted_twice(fam: str) -> dict:
    """Two passed dry runs, each left behind by a context it cleared."""
    m = meta(fam, "passed", "passed", launch_shape="MOCK-tried")
    rows = [r for r in store.design_rows() if r["family"] == fam]
    for k in (1, 2):
        store.write_meta({"context": rows[k]["context"], "attempts": [
            {"attempt": 1, "state": "passed", "dryrun_attempt": k, "dispatched_at": "2026-11-20T11:00:00Z",
             "finished_at": "2026-11-20T11:30:00Z", "launch_shape": "MOCK-other"}]})  # fmt: skip
    return m


HOLDS = {
    "one read as contaminated": lambda fam: meta(fam, "failed", contaminated=True),
    "two failed": lambda fam: meta(fam, "failed", "failed"),
    "three with no answer": lambda fam: meta(fam, "lost", "lost", "lost"),
    "two passed ones left behind": _drifted_twice,
}


def _edit_env(path):
    p = json.loads(json.dumps(POLICY))
    p["env"]["pass"].append("MOCK_VAR")
    path.write_text(json.dumps(p))


def _edit_effort(path):
    p = json.loads(json.dumps(POLICY))
    p["models"]["sol61"]["effort"] = "MOCK-effort"
    p["models"]["opus"]["effort"] = "MOCK-effort"
    path.write_text(json.dumps(p))


EDITS = {
    "the env rule gains a name": _edit_env,
    "the model's effort changes": _edit_effort,
    "the file is half written": lambda path: path.write_text("{"),
    "the file nests 100,000 deep": lambda path: path.write_bytes(DEEP),
    "the file is not UTF-8": lambda path: path.write_bytes(b'{"models": "\xff"}'),
    "the file is gone": lambda path: path.unlink(),
}


@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.parametrize("hold", list(HOLDS))
@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_hold_outlasts_any_change_to_the_launch_until_a_person_sends_the_next(subfleet, capsys, family, hold, edit):
    """verify-regress R3: an edit to Subfleet's policy, or a policy file that could not be read, turned a held model
    due, and `cutoff tick` sent a new dry run that no person had asked for."""
    write_policy(POLICY)
    dryrun.write_meta(HOLDS[hold](family))
    assert dryrun.standing(family) == "held"
    before = dryrun.signature(family)
    EDITS[edit](paths.JOBS.parent / "policy.json")
    assert dryrun.signature(family) != before and dryrun.current(family) == []
    assert dryrun.standing(family) == "held" and not dryrun.passed(family)
    assert dryrun.main(family=family, show=lambda job_id: None) == 0
    assert subfleet == [] and f"holding {family}" in capsys.readouterr().out
    write_policy(POLICY)  # the edit undone: the same hold, now current
    assert dryrun.standing(family) == "held"
    EDITS[edit](paths.JOBS.parent / "policy.json")
    dryrun.main(family=family, again=True, show=lambda job_id: None)  # the person's action
    sent = dryrun.read_meta(family)["attempts"][-1]
    assert len(subfleet) == 1 and sent["again"] is True and sent["signature"] == dryrun.signature(family)
    assert dryrun.standing(family) == "live"
    m = dryrun.read_meta(family)
    m["attempts"][-1].update(state="passed", finished_at="2026-11-20T12:00:00Z", launch_shape="MOCK-tried")
    dryrun.write_meta(m)
    # Sent while the policy file did not read, the person's dry run is not bound, so its pass clears nothing and the
    # tick sends a new one (fix run 8, C1).
    assert dryrun.standing(family) == ("passed" if edit in ("the env rule gains a name", "the model's effort changes") else "due")


def test_the_policy_file_flips_between_held_and_held_while_it_is_rewritten(subfleet):
    """verify-regress R3's second scenario: held, then a half-written file, then the whole file again."""
    write_policy(POLICY)
    dryrun.write_meta(meta("opus", "failed", "failed"))
    seen = [dryrun.standing("opus")]
    (paths.JOBS.parent / "policy.json").write_text("{")
    seen.append(dryrun.standing("opus"))
    dryrun.main(family="opus", show=lambda job_id: None)
    write_policy(POLICY)
    seen.append(dryrun.standing("opus"))
    assert seen == ["held", "held", "held"] and subfleet == []


def test_a_person_sent_dry_run_that_fails_under_an_earlier_launch_holds_again(subfleet):
    """The dry run a person sends with `--again` is that hold's last try: when it fails, the hold is back, whatever
    launch is current by then."""
    write_policy(POLICY)
    dryrun.write_meta(meta("sol", "failed", "failed"))
    dryrun.main(family="sol", again=True, show=lambda job_id: None)
    assert dryrun.standing("sol") == "live" and len(subfleet) == 1
    _edit_env(paths.JOBS.parent / "policy.json")
    assert dryrun.standing("sol") == "live"  # the person's dry run is still out: no new dry run goes until it ends
    m = dryrun.read_meta("sol")
    m["attempts"][-1]["state"] = "failed"
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "held"


def test_standing_reads_the_policy_once_so_a_rewrite_cannot_hide_the_held_launch(monkeypatch):
    """A file rewritten between two reads could show the held launch as an earlier one, then as no launch at all."""
    write_policy(POLICY)
    dryrun.write_meta(meta("opus", "failed", "failed"))
    real, reads = dryrun.provider_policy, []

    def rewritten_after_the_first_read(family):
        reads.append(family)
        return real(family) if len(reads) == 1 else {"model": {"id": "MOCK-rewritten"}, "env": None}

    monkeypatch.setattr(dryrun, "provider_policy", rewritten_after_the_first_read)
    assert dryrun.standing("opus") == "held" and len(reads) == 1


def test_an_earlier_launchs_dry_runs_count_drift_within_their_own_launch():
    """Legacy context attempts (no `dryrun_attempt`) count by time, and a later pass of the same launch closes the
    earlier one's window whichever launch is current, so a change of the launch adds no hold."""
    write_policy(POLICY)
    m = meta("opus", "passed", "passed")
    m["attempts"][0].update(finished_at="2026-11-20T10:00:00Z", launch_shape="MOCK-x")
    m["attempts"][1].update(finished_at="2026-11-20T12:00:00Z", launch_shape="MOCK-y")
    dryrun.write_meta(m)
    row = next(r for r in store.design_rows() if r["family"] == "opus")
    store.write_meta({"context": row["context"], "attempts": [
        {"attempt": 1, "state": "passed", "dispatched_at": "2026-11-20T13:00:00Z", "launch_shape": "MOCK-z"}]})  # fmt: skip
    assert [dryrun.drifted("opus", a) for a in m["attempts"]] == [0, 1] and dryrun.standing("opus") == "passed"
    _edit_env(paths.JOBS.parent / "policy.json")
    assert [dryrun.drifted("opus", a) for a in m["attempts"]] == [0, 1] and dryrun.standing("opus") == "due"


def test_a_dry_run_sent_without_a_person_never_releases_an_earlier_hold(subfleet):
    write_policy(POLICY)
    m = meta("sol", "failed", "failed")
    _edit_env(paths.JOBS.parent / "policy.json")
    m["attempts"].append({"attempt": 3, "state": "passed", "signature": dryrun.signature("sol"), "launch_shape": "MOCK-tried",
                          **BOUND})  # fmt: skip
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "held"
    m["attempts"][-1]["again"] = True
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "passed"


def test_an_again_that_subfleet_refuses_leaves_the_hold(subfleet, monkeypatch, capsys):
    write_policy(POLICY)
    dryrun.write_meta(meta("opus", "failed", "failed"))
    _edit_env(paths.JOBS.parent / "policy.json")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=1, stdout="", stderr="MOCK: lanes closed"))
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 0
    assert len(dryrun.read_meta("opus")["attempts"]) == 2 and dryrun.standing("opus") == "held"
    assert "subfleet refused the opus dry run" in capsys.readouterr().out


def test_again_marks_a_dry_run_only_when_it_ends_a_hold(subfleet):
    """`--again` on a model that nothing holds sends an ordinary dry run, which releases no hold that comes later."""
    write_policy(POLICY)
    dryrun.write_meta(meta("sol", "failed", "submitted", job_id="MOCK-out"))
    _edit_env(paths.JOBS.parent / "policy.json")
    assert dryrun.standing("sol") == "due"  # one failed and one still out under the earlier launch: nothing holds
    dryrun.main(family="sol", again=True, show=lambda job_id: None)
    m = dryrun.read_meta("sol")
    assert len(subfleet) == 1 and len(m["attempts"]) == 3 and "again" not in m["attempts"][2]
    m["attempts"][1]["state"] = "failed"  # the earlier launch's second dry run fails after all
    m["attempts"][2].update(state="passed", launch_shape="MOCK-tried")
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "held"


@pytest.mark.parametrize("family", design.FAMILIES)
def test_the_held_line_names_the_contexts_that_left_an_earlier_launchs_dry_runs_behind(subfleet, capsys, family):
    write_policy(POLICY)
    dryrun.write_meta(_drifted_twice(family))
    _edit_env(paths.JOBS.parent / "policy.json")
    dryrun.main(family=family, show=lambda job_id: None)
    out = capsys.readouterr().out
    rows = [r for r in store.design_rows() if r["family"] == family]
    assert f"holding {family}" in out and f"{rows[1]['context']} a1" in out and f"{rows[2]['context']} a1" in out
    assert json.loads((paths.OUTPUTS / "dryrun.json").read_text())[family]["standing"] == "held"


# ----------------------------------------------------------------------------- 4. drift that no current dry run tried


def _cleared_then_policy_edit(fam, monkeypatch, c1_finished, changed=True):
    """verify-drift's case: a1 passes and clears c1; Subfleet's policy changes; a2 passes; then c1 comes back."""
    pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T10:30:00Z")
    assert att["dryrun_attempt"] == 1
    _edit_env(paths.JOBS.parent / "policy.json")  # a change the MOCK launch records need not show (fix run 8, C1)
    assert dryrun.standing(fam) == "due"
    pass_dry_run(fam, "2026-11-20T11:00:00Z")
    assert [a["attempt"] for a in dryrun.current(fam)] == [2]
    lane_folder(fam, paths.JOBS / att["job_id"] / "a1", launch_changed=changed)
    info = done(att["job_id"], c1_finished)
    monkeypatch.setattr(collect, "show", lambda job_id: info if job_id == att["job_id"] else None)
    # Collection first sees c1 finished after a2 went out (fix run 8, B5: with no end time from Subfleet, that time
    # decides). The store's clock still read the time c1 was sent, so it moves on here.
    monkeypatch.setattr(store, "now", lambda: "2026-11-20T11:45:00Z")
    collect.main()
    return row


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_launch_no_dry_run_tried_leaves_the_current_one_behind_whoever_cleared_it(subfleet, monkeypatch, capsys, family):
    row = _cleared_then_policy_edit(family, monkeypatch, "2026-11-20T11:30:00Z")
    a1, a2 = dryrun.read_meta(family)["attempts"]
    assert dryrun.launched_otherwise(family, a2) == [f"{row['context']} a1"]
    assert dryrun.standing(family) == "due" and dryrun.authorizing(family) is None
    sent = len(subfleet)
    monkeypatch.setattr(store, "now", lambda: "2026-11-20T12:00:00Z")
    assert dispatch.main(family=family) == 0
    assert len(subfleet) == sent and f"holding {family}: its dry run has not passed" in capsys.readouterr().out
    dryrun.main(family=family, show=lambda job_id: None)
    assert len(subfleet) == sent + 1 and dryrun.standing(family) == "live"


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_launch_the_clearing_dry_run_tried_leaves_the_current_one_standing(subfleet, monkeypatch, family):
    """A context sent before a change of the launch, launched as its own dry run tried, counts against no later one."""
    row = _cleared_then_policy_edit(family, monkeypatch, "2026-11-20T11:30:00Z", changed=False)
    m = dryrun.read_meta(family)
    m["attempts"][1]["launch_shape"] = "MOCK-the-changed-launch"  # the current dry run tried another shape
    dryrun.write_meta(m)
    a1, a2 = m["attempts"]
    assert dryrun.launched_otherwise(family, a1) == [] and dryrun.launched_otherwise(family, a2) == []
    assert dryrun.standing(family) == "passed" and dryrun.authorizing(family)["attempt"] == 2
    c = store.read_meta(row["context"])
    c["attempts"][0]["lane_launch_shapes"] = ["MOCK-untried"]  # another lane of it launched in a shape neither tried
    store.write_meta(c)
    assert dryrun.launched_otherwise(family, a2) == [f"{row['context']} a1"] and dryrun.standing(family) == "due"


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_context_that_ended_before_the_current_dry_run_finished_does_not_count_against_it(subfleet, monkeypatch, family):
    row = _cleared_then_policy_edit(family, monkeypatch, "2026-11-20T10:45:00Z")
    a1, a2 = dryrun.read_meta(family)["attempts"]
    assert dryrun.launched_otherwise(family, a1) == [f"{row['context']} a1"]  # the dry run that cleared it, as before
    assert dryrun.launched_otherwise(family, a2) == [] and dryrun.standing(family) == "passed"


@pytest.mark.parametrize("c1_finished", [None, "MOCK-time", 1763632800])
def test_a_context_with_no_end_time_on_record_counts_against_the_current_dry_run(subfleet, monkeypatch, c1_finished):
    """The context went out before the current dry run finished, so the time it went out says nothing about when
    its lane launched."""
    row = _cleared_then_policy_edit("sol", monkeypatch, c1_finished)
    a1, a2 = dryrun.read_meta("sol")["attempts"]
    assert dryrun._when(store.read_meta(row["context"])["attempts"][0].get("finished_at")) is None
    assert dryrun.launched_otherwise("sol", a2) == [f"{row['context']} a1"] and dryrun.standing("sol") == "due"


def _two_dry_runs(fam: str, second: dict) -> list[dict]:
    """An earlier launch's passed dry run, which cleared the family's first contexts, and the current one."""
    m = meta(fam, "passed", launch_shape="MOCK-tried", **second)
    m["attempts"][0]["attempt"] = 2
    m["attempts"].insert(0, {"attempt": 1, "state": "passed", "signature": "MOCK-earlier", "launch_shape": "MOCK-tried",
                             "finished_at": "2026-11-20T09:00:00Z"})  # fmt: skip
    dryrun.write_meta(m)
    return m["attempts"]


def _ended(fam: str, which: int, finished_at, **extra) -> str:
    """A context attempt that dry run 1 cleared, whose job ended at `finished_at` in a shape no dry run tried."""
    row = [r for r in store.design_rows() if r["family"] == fam][which]
    store.write_meta({"context": row["context"], "attempts": [
        {"attempt": 1, "state": "passed", "dryrun_attempt": 1, "dispatched_at": "2026-11-20T09:30:00Z",
         "finished_at": finished_at, "launch_shape": "MOCK-untried", **extra}]})  # fmt: skip
    return f"{row['context']} a1"


@pytest.mark.parametrize(
    "second, counted",
    [
        ({"finished_at": "2026-11-20T11:00:00Z", "dispatched_at": "2026-11-20T10:50:00Z"}, [False, False, True, True]),
        ({"dispatched_at": "2026-11-20T10:50:00Z"}, [False, True, True, True]),  # no finish on record: from when it went out
        ({"finished_at": "MOCK-time", "dispatched_at": "2026-11-20T10:50:00Z"}, [False, True, True, True]),
        ({}, [True, True, True, True]),  # no time at all: every such context counts
    ],
)
def test_a_context_counts_against_a_later_dry_run_from_the_second_that_dry_run_finished(second, counted):
    a1, a2 = _two_dry_runs("opus", second)
    ends = ["2026-11-20T10:45:00Z", "2026-11-20T10:55:00Z", "2026-11-20T11:00:00Z", "2026-11-20T11:30:00+00:00"]
    names = [_ended("opus", k, end) for k, end in enumerate(ends)]
    assert dryrun.launched_otherwise("opus", a2) == [n for n, c in zip(names, counted) if c]
    assert dryrun.launched_otherwise("opus", a1) == names  # the dry run that cleared them, whatever the times
    assert dryrun.standing("opus") == "due"


def test_a_context_cleared_by_a_dry_run_that_is_not_on_record_counts_against_every_later_one():
    a1, a2 = _two_dry_runs("sol", {"finished_at": "2026-11-20T11:00:00Z"})
    name = _ended("sol", 0, "2026-11-20T11:30:00Z", dryrun_attempt=7, launch_shape="MOCK-tried", lane_launch_shapes=["MOCK-untried"])
    assert dryrun.launched_otherwise("sol", a2) == [name] and dryrun.launched_otherwise("sol", a1) == [name]


def test_a_lane_whose_launch_record_cannot_be_read_leaves_the_dry_runs_behind(subfleet, capsys):
    """`collect.lane_launches` gives a lane whose launch record cannot be read a shape that no dry run tried."""
    unreadable = getattr(collect, "UNREADABLE", "unreadable")
    a1, a2 = _two_dry_runs("opus", {"finished_at": "2026-11-20T11:00:00Z"})
    name = _ended("opus", 0, "2026-11-20T11:30:00Z", launch_shape="MOCK-tried", lane_launch_shapes=[unreadable, "MOCK-tried"])
    assert dryrun.launched_otherwise("opus", a1) == [name] and dryrun.launched_otherwise("opus", a2) == [name]
    assert dryrun.standing("opus") == "due"
    m = dryrun.read_meta("opus")
    m["attempts"][0]["signature"] = dryrun.signature("opus")  # both of the current launch: two left behind hold the model
    dryrun.write_meta(m)
    assert dryrun.standing("opus") == "held"
    dryrun.main(family="opus", show=lambda job_id: None)
    assert capsys.readouterr().out.count(name) == 1 and subfleet == []  # the held line names the context once


# ----------------------------------------------------------------------------- 5. Subfleet's policy and the signature


def test_a_deeply_nested_policy_reads_as_unreadable_and_raises_nothing():
    paths.JOBS.parent.mkdir(parents=True, exist_ok=True)
    (paths.JOBS.parent / "policy.json").write_bytes(DEEP)
    assert dryrun.provider_policy("sol") is None and isinstance(dryrun.signature("sol"), str)
    assert dryrun.standing("sol") == "due"


def test_the_signature_does_not_depend_on_the_order_of_the_policys_keys():
    write_policy({**POLICY, "env": {"pass": ["PATH"], "set": {"A": "1", "B": "2"}}})
    sig = dryrun.signature("sol")
    write_policy({**POLICY, "env": {"set": {"B": "2", "A": "1"}, "pass": ["PATH"]}})
    assert dryrun.signature("sol") == sig


def test_a_pin_that_names_a_models_id_resolves_to_that_model(monkeypatch):
    """verify-drift: no test covered the id branch, so a mutation that disabled it survived."""
    write_policy(POLICY)
    monkeypatch.setattr(design, "PIN", {**design.PIN, "sol": "gpt-6.1-sol"})
    model = {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra"}
    assert dryrun.provider_policy("sol") == {"model": model, "env": {"pass": ["PATH"]}}
    sig = dryrun.signature("sol")
    p = json.loads(json.dumps(POLICY))
    p["models"]["sol61"]["effort"] = "MOCK-effort"
    write_policy(p)
    assert dryrun.signature("sol") != sig


@pytest.mark.parametrize("family", design.FAMILIES)
def test_one_dispatch_reads_subfleets_policy_once(subfleet, monkeypatch, family):
    """verify-drift: a policy file rewritten between `passed()` and `authorizing()` sent a context with no dry run named."""
    write_policy(POLICY)
    pass_dry_run(family, "2026-11-20T10:00:00Z")
    real = dryrun.authorizing

    def rewritten_first(fam):
        _edit_effort(paths.JOBS.parent / "policy.json")
        return real(fam)

    monkeypatch.setattr(dryrun, "authorizing", rewritten_first)
    row, att = dispatch_one(family, monkeypatch, "2026-11-20T11:00:00Z")
    assert att["dryrun_attempt"] == 1
    assert dryrun.standing(family) == "due"  # the next dispatch reads the new policy, and waits for a new dry run


# ------------------------------------------------- which passed dry run clears the next context (verify-drift survivors)


def test_the_latest_of_two_standing_dry_runs_clears_the_next_context():
    """A person's `--again` after an earlier launch's hold can leave two current passed dry runs; the newer clears."""
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "passed", "signature": sig, "launch_shape": "MOCK-a", **BOUND},
        {"attempt": 2, "state": "failed", "signature": "MOCK-earlier"},
        {"attempt": 3, "state": "failed", "signature": "MOCK-earlier"},
        {"attempt": 4, "state": "passed", "signature": sig, "launch_shape": "MOCK-a", "again": True, **BOUND},
    ]})  # fmt: skip
    assert dryrun.standing("opus") == "passed" and dryrun.authorizing("opus")["attempt"] == 4


def test_a_passed_dry_run_left_behind_never_clears_a_context_while_another_stands():
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "passed", "signature": sig, "launch_shape": "MOCK-a", "finished_at": "2026-11-20T10:00:00Z",
         **BOUND},
        {"attempt": 2, "state": "failed", "signature": "MOCK-earlier"},
        {"attempt": 3, "state": "failed", "signature": "MOCK-earlier"},
        {"attempt": 4, "state": "passed", "signature": sig, "launch_shape": "MOCK-b", "again": True,
         "finished_at": "2026-11-20T11:00:00Z", **BOUND},
    ]})  # fmt: skip
    row = next(r for r in store.design_rows() if r["family"] == "opus")
    store.write_meta({"context": row["context"], "attempts": [
        {"attempt": 1, "state": "passed", "dryrun_attempt": 4, "dispatched_at": "2026-11-20T12:00:00Z",
         "finished_at": "2026-11-20T12:30:00Z", "launch_shape": "MOCK-a"}]})  # fmt: skip
    atts = dryrun.read_meta("opus")["attempts"]
    assert [dryrun.drifted("opus", a) for a in (atts[0], atts[3])] == [0, 1]  # attempt 1 tried the shape the context showed
    assert dryrun.standing("opus") == "passed" and dryrun.authorizing("opus")["attempt"] == 1


# ----------------------------------------------------------------------------- 6. the job id dispatch keeps


@pytest.mark.parametrize(
    "job_id",
    [
        "20261207-120000-tcf ACCT-4532-0151-1283-0366 /Users/MOCK-private/evidence/MOCKfile.md",
        "20261207-120000-tcf-ACCT-4532-0151-1283-0366\n",
        "MOCK-1",
        "20261207-120000-",
        5,
        ["20261207-120000-MOCK"],
        {"id": "20261207-120000-MOCK"},
    ],
)
def test_dispatch_records_no_job_id_that_does_not_read_as_subfleets(subfleet, monkeypatch, capsys, job_id):
    """verify-publictext: dispatch kept the first job_id Subfleet's output gave, unchecked, and the tables published it."""
    pass_dry_run("opus", "2026-11-20T10:00:00Z")
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"job_id": job_id}) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    folder = paths.PRIVATE / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for pid in {r["prompt"] for r in store.design_rows()}:
        (folder / f"{pid}.md").write_text(f"MOCK prompt {pid}\n")
        hashes[pid] = dryrun.hashlib.sha256(f"MOCK prompt {pid}\n".encode()).hexdigest()
    monkeypatch.setattr(dispatch, "prompt_hashes", lambda: hashes)
    assert dispatch.main(family="opus") == 0
    out = capsys.readouterr().out
    assert len(calls) == 1  # treated as a refusal: nothing more goes for that model this tick
    assert all(not store.read_meta(r["context"])["attempts"] for r in store.design_rows())
    assert "refusing to record" in out and "ACCT" not in out and "MOCK-private" not in out
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({"job_id": subfleet_id(cmd[cmd.index("-n") + 1])}) + "\n", stderr=""))  # fmt: skip
    assert dispatch.main(family="opus", limit=1) == 0
    kept = [(r["name"], a["job_id"]) for r in store.design_rows() for a in store.read_meta(r["context"])["attempts"]]
    assert [job for _, job in kept] == [subfleet_id(name) for name, _ in kept] and len(kept) == 1


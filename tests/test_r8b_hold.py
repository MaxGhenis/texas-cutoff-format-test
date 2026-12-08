"""Fix run 8, wave 2, the dry-run hold (hold-spec.md, fix run 8 revision): a dry run binds to the policy reading it
was sent under and to its lane's launch record (C1); a contamination finding needs a fresh clean pass of its launch
(C2); an invalid record list holds the model with one fixed line (rule 0, C3); `--again` refuses while the last one
sent with `--again` is out (C4); and the dry-run record and Subfleet's policy read as strict JSON (A3). Every record
here is MOCK; no test starts a command."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
from test_dryrun import GOOD, record, subfleet_id, write_attempt, write_policy

from cutoff import audit, dispatch, dryrun, paths

POLICY_A = {"models": {"sol61": {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra"},
                       "opus": {"provider": "claude", "id": "claude-opus-5-5"}},
            "env": {"pass": ["PATH"]}}  # fmt: skip
# Another environment rule: the launch record cannot show it (Subfleet drops the launch's added variables).
POLICY_B = {**POLICY_A, "env": {"pass": ["PATH", "MOCK_VAR"]}}
FAMILIES = ("opus", "sol")


def edited(policy: dict, fam: str, **change) -> dict:
    """`policy` with the family's model entry changed."""
    out = json.loads(json.dumps(policy))
    out["models"]["opus" if fam == "opus" else "sol61"].update(change)
    return out


@pytest.fixture
def runs(monkeypatch):
    """A registration that stands and a Subfleet that accepts every run; `runs.during` runs while Subfleet answers."""
    monkeypatch.setattr(dispatch, "registration_problems", lambda: [])
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    sent = SimpleNamespace(cmds=[], during=None)

    def fake_run(cmd, **kwargs):
        sent.cmds.append(cmd)
        if sent.during:
            sent.during()
        out = json.dumps({"job": {"job_id": subfleet_id(cmd[cmd.index("-n") + 1])}}) + "\n"
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return sent


def done(job: str) -> dict:
    return {"job": {"state": "succeeded", "finished_at": "2026-11-20T10:00:00Z"},
            "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}  # fmt: skip


def send_and_pass(fam: str, launch=None) -> dict:
    """Send the family's next dry run through `cutoff dryrun`, give its lane a clean answer (and `launch` as its
    launch record, if given), collect it, and return its record."""
    assert dryrun.main(family=fam, show=lambda job_id: None) == 0
    job = dryrun.read_meta(fam)["attempts"][-1]["job_id"]
    write_attempt(paths.JOBS / job / "a1", fam, GOOD)
    if launch is not None:
        (paths.JOBS / job / "a1" / "launch.json").write_text(json.dumps(launch))
    assert dryrun.main(family=fam, show=lambda job_id: done(job) if job_id == job else None) == 0
    return next(a for a in dryrun.read_meta(fam)["attempts"] if a.get("job_id") == job)


# ------------------------------------------------------------------- C1: a dry run binds to the policy it was sent under


@pytest.mark.parametrize("family", FAMILIES)
def test_a_dry_run_sent_and_launched_under_one_policy_reading_is_bound_and_clears(runs, family):
    write_policy(POLICY_A)
    att = send_and_pass(family)
    assert att["state"] == "passed" and att["policy"] == dryrun.provider_policy(family) and att["bound"] is True
    assert dryrun.standing(family) == "passed" and dryrun.authorizing(family)["attempt"] == 1 and len(runs.cmds) == 1


@pytest.mark.parametrize("family", FAMILIES)
def test_a_policy_rewritten_while_subfleet_answers_leaves_the_dry_run_unbound(runs, family):
    """Round 3's replay: Subfleet took the run under policy A, the file became B before `submit` returned, and the pass
    cleared B before any B dry run. Now the record keeps A's reading and A's signature, and clears nothing."""
    write_policy(POLICY_A)
    sig_a, reading_a = dryrun.signature(family), dryrun.provider_policy(family)
    runs.during = lambda: write_policy(POLICY_B)
    att = send_and_pass(family)
    assert att["signature"] == sig_a and att["policy"] == reading_a and att["bound"] is False
    assert att["state"] == "passed" and not dryrun.passed(family) and dryrun.standing(family) == "live"  # B's own dry run
    write_policy(POLICY_A)
    m = dryrun.read_meta(family)
    m["attempts"] = m["attempts"][:1]
    dryrun.write_meta(m)
    assert dryrun.standing(family) == "due" and dryrun.authorizing(family) is None  # under A it clears nothing either


@pytest.mark.parametrize("family", FAMILIES)
def test_a_dry_run_sent_while_the_policy_does_not_read_is_unbound(runs, family):
    assert dryrun.main(family=family, show=lambda job_id: None) == 0  # no policy file: both readings are None
    sent = dryrun.read_meta(family)["attempts"][0]
    assert sent["state"] == "submitted" and sent["policy"] is None and sent["bound"] is False  # the public flag too
    m = dryrun.read_meta(family)
    m["attempts"] = []
    dryrun.write_meta(m)
    runs.cmds.clear()
    att = send_and_pass(family)
    assert att["state"] == "passed" and att["policy"] is None and att["bound"] is False
    assert len(runs.cmds) == 2 and dryrun.standing(family) == "live"  # the pass clears nothing: the tick sends another


@pytest.mark.parametrize(
    "family, change",
    [("sol", {"effort": "high"}), ("sol", {"id": "MOCK-sol-id"}), ("opus", {"effort": "max"}), ("opus", {"id": "MOCK-opus-id"})],
)
def test_a_lane_whose_launch_shows_another_model_or_effort_than_the_reading_is_unbound(runs, family, change):
    """The audit passes the launch (it pins its own model and effort), but the lane did not launch what the policy
    reading named, so the policy changed before the launch: the pass clears nothing."""
    write_policy(edited(POLICY_A, family, **change))
    att = send_and_pass(family)
    assert att["state"] == "passed", att["problems"]
    assert att["bound"] is False and len(runs.cmds) == 2 and dryrun.standing(family) == "live"


@pytest.mark.parametrize("family", FAMILIES)
def test_an_effort_the_reading_does_not_name_in_the_launch_leaves_it_unbound(family):
    rec = record(family, GOOD)["launch"]
    model = audit.CLAUDE_MODEL if family == "opus" else audit.CODEX_MODEL
    effort = None if family == "opus" else audit.CODEX_EFFORT
    want = {"model": {"provider": "MOCK", "id": model, "effort": effort}, "env": None}
    assert dryrun.launch_names(family, rec, want)
    assert not dryrun.launch_names(family, rec, None) and not dryrun.launch_names(family, None, want)
    extra = json.loads(json.dumps(rec))
    if family == "opus":
        extra["argv"] += ["--effort", "max"]
    else:
        extra["argv"] += ["-c", "model_reasoning_effort=ultra"]  # given twice
    assert not dryrun.launch_names(family, extra, want)
    other = json.loads(json.dumps(rec))
    other["argv"][other["argv"].index("--model" if family == "opus" else "-m") + 1] = "MOCK-model"
    assert not dryrun.launch_names(family, other, want)


def sha(text: str) -> str:
    return dryrun.hashlib.sha256(text.encode()).hexdigest()


def test_a_pass_recorded_before_fix_run_8_is_not_bound():
    write_policy(POLICY_A)
    sig = dryrun.signature("sol")
    dryrun.write_meta({"family": "sol", "attempts": [
        {"attempt": 1, "state": "passed", "signature": sig, "prompt_sha256": sha(dryrun.PROMPT), "launch_shape": "MOCK"}]})
    assert dryrun.standing("sol") == "due" and dryrun.authorizing("sol") is None
    m = dryrun.read_meta("sol")
    m["attempts"][0].update(policy=dryrun.provider_policy("sol"), bound=True)
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "passed"


def test_unbound_passes_left_behind_still_count_toward_the_drift_stop(monkeypatch):
    monkeypatch.setattr(dryrun, "drifted", lambda fam, a: 1 if a.get("state") == "passed" else 0)
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": k, "state": "passed", "signature": sig, "launch_shape": "MOCK"} for k in (1, 2)]})
    assert dryrun.standing("opus") == "held"


# ------------------------------------------------- C2: a contamination finding needs a fresh clean pass of its launch


def atts(*specs) -> list[dict]:
    """MOCK dry runs numbered 1, 2, ...: each spec is (state, signature, extra)."""
    out = []
    for k, (state, sig, extra) in enumerate(specs, 1):
        out.append({"attempt": k, "state": state, "signature": sig, "policy": {"MOCK": 1}, "bound": True, **extra})
    return out


@pytest.mark.parametrize("second", ["lost", "withdrawn"])
def test_a_contaminated_again_then_an_again_with_no_answer_is_not_passed(second):
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": atts(
        ("passed", sig, {}), ("failed", sig, {"again": True, "contaminated": True}), (second, sig, {"again": True}))})
    assert dryrun.standing("opus") == "due" and dryrun.authorizing("opus") is None


@pytest.mark.parametrize("second", ["lost", "withdrawn"])
def test_a_plain_failed_again_then_an_again_with_no_answer_stays_passed(second):
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": atts(
        ("passed", sig, {}), ("failed", sig, {"again": True}), (second, sig, {"again": True}))})
    assert dryrun.standing("opus") == "passed" and dryrun.authorizing("opus")["attempt"] == 1


def test_contamination_blocks_only_older_passes_of_its_own_launch():
    sig = dryrun.signature("opus")
    dirty = ("failed", sig, {"contaminated": True})
    other = ("failed", "MOCK-X", {"contaminated": True})
    cases = [
        ([("passed", sig, {}), dirty], "held"),  # no `--again`: the finding is in the window and stops the launch
        ([dirty, ("passed", sig, {})], "passed"),  # a later clean pass clears it
        ([("passed", sig, {}), dirty, ("passed", sig, {"bound": False})], "held"),  # an unbound later pass does not
        ([("passed", sig, {}), ("passed", "MOCK-X", {}), other], "held"),  # another launch's finding stops by rule 4
    ]
    for specs, want in cases:
        dryrun.write_meta({"family": "opus", "attempts": atts(*specs)})
        assert dryrun.standing("opus") == want, specs
    dryrun.write_meta({"family": "opus", "attempts": atts(
        ("passed", sig, {}), dirty, ("passed", sig, {}), ("lost", sig, {"again": True}))})
    assert dryrun.standing("opus") == "passed" and dryrun.authorizing("opus")["attempt"] == 3  # never the older pass


# ------------------------------------------------------------------------ C3: rule 0, an invalid record list


def raw_meta(fam: str, text: str) -> None:
    dryrun.folder().mkdir(parents=True, exist_ok=True)
    (dryrun.folder() / f"{fam}.json").write_text(text)


def good(**change) -> list[dict]:
    sig = dryrun.signature("opus")
    base = [{"attempt": 1, "state": "failed", "signature": sig}, {"attempt": 2, "state": "passed", "signature": sig,
            "policy": {"MOCK": 1}, "bound": True}]  # fmt: skip
    base[1].update(change)
    return base


INVALID = {
    "attempt zero": (good(attempt=0), "RECORD_ATTEMPT"),
    "attempt true": (good(attempt=True), "RECORD_ATTEMPT"),
    "attempt text": (good(attempt="2"), "RECORD_ATTEMPT"),
    "attempt missing": ([{"state": "passed"}], "RECORD_ATTEMPT"),
    "attempt 2.0": (good(attempt=2.0), "RECORD_ATTEMPT"),
    "two share a number": (good(attempt=1), "RECORD_ORDER"),
    "out of order": (list(reversed(good())), "RECORD_ORDER"),
    "open names a later dry run": (good(again=True, open=[3]), "RECORD_OPEN"),
    "open names itself": (good(again=True, open=[2]), "RECORD_OPEN"),
    "open is text": (good(again=True, open="1"), "RECORD_OPEN"),
    "open holds true": (good(again=True, open=[True]), "RECORD_OPEN"),
    "again is text": (good(again="yes"), "RECORD_AGAIN"),
    "again is null": (good(again=None), "RECORD_AGAIN"),
    "state unknown": (good(state="queued"), "RECORD_STATE"),
    "state missing": ([{"attempt": 1}], "RECORD_STATE"),
}


@pytest.mark.parametrize("name", INVALID)
def test_an_invalid_record_list_holds_the_model_with_one_fixed_line(runs, capsys, name):
    entries, fault = INVALID[name]
    dryrun.write_meta({"family": "opus", "attempts": entries})
    before = (dryrun.folder() / "opus.json").read_bytes()
    assert dryrun.standing("opus") == "held" and not dryrun.passed("opus")
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    out = capsys.readouterr().out
    line = dryrun.INVALID_LINE.format(family="opus", fault=getattr(dryrun, fault), path=dryrun.folder() / "opus.json")
    assert line in out.splitlines() and runs.cmds == []
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 1  # `--again` does not end this hold
    out = capsys.readouterr().out
    assert dryrun.AGAIN_INVALID.format(family="opus") in out.splitlines() and runs.cmds == []
    assert (dryrun.folder() / "opus.json").read_bytes() == before  # nothing recorded
    assert "MOCK" not in line and "queued" not in out and "yes" not in out


UNREAD = {
    "not JSON": "MOCK not JSON",
    "NaN": '{"family": "opus", "attempts": [{"attempt": 1, "state": "failed", "tool_calls": NaN}]}',
    "Infinity deep": '{"family": "opus", "attempts": [{"attempt": 1, "state": "failed", "x": [{"y": -Infinity}]}]}',
    "float overflow": '{"family": "opus", "attempts": [{"attempt": 1, "state": "failed", "x": 1e999}]}',
    "int overflow": '{"family": "opus", "attempts": [{"attempt": 1, "state": "failed", "x": 1' + "0" * 400 + "}]}",
    "a list": "[]",
    "no attempts": '{"family": "opus"}',
    "attempts not a list": '{"family": "opus", "attempts": {}}',
    "an attempt not an object": '{"family": "opus", "attempts": [1]}',
    "another model's record": '{"family": "sol", "attempts": []}',
    "nested too deep": '{"family": "opus", "attempts": [' + "[" * 100000 + "]" * 100000 + "]}",
}


@pytest.mark.parametrize("name", UNREAD)
def test_a_dry_run_record_that_does_not_read_holds_the_model_and_is_never_rewritten(runs, capsys, name):
    raw_meta("opus", UNREAD[name])
    before = (dryrun.folder() / "opus.json").read_bytes()
    assert dryrun.record_fault("opus") == dryrun.RECORD_UNREAD and dryrun.standing("opus") == "held"
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    out = capsys.readouterr().out
    assert dryrun.INVALID_LINE.format(family="opus", fault=dryrun.RECORD_UNREAD, path=dryrun.folder() / "opus.json") in out
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 1 and runs.cmds == []
    assert (dryrun.folder() / "opus.json").read_bytes() == before
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())["opus"]
    assert public["standing"] == "held" and public["record_fault"] == dryrun.RECORD_UNREAD


def test_a_directory_in_place_of_the_record_holds_the_model():
    (dryrun.folder() / "opus.json").mkdir(parents=True)
    assert dryrun.record_fault("opus") == dryrun.RECORD_UNREAD and dryrun.standing("opus") == "held"


def test_rule_0_comes_before_the_reading():
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "state": "review"}, {"attempt": 1, "state": "failed"}]})
    assert dryrun.standing("opus") == "held"


def test_two_again_records_that_share_a_number_hold_instead_of_hiding_the_newer():
    """Round 3's replay: two `--again` records numbered 3; the older pass hid the newer submitted retry."""
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": atts(
        ("failed", sig, {}), ("failed", sig, {}))
        + [{"attempt": 3, "state": "passed", "signature": sig, "again": True, "policy": {"M": 1}, "bound": True},
           {"attempt": 3, "state": "submitted", "signature": sig, "again": True}]})  # fmt: skip
    assert dryrun.standing("opus") == "held" and dryrun.record_fault("opus") == dryrun.RECORD_ORDER


def test_a_retry_with_no_attempt_number_holds_instead_of_leaving_an_earlier_failure_in_control():
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": atts(("failed", sig, {"again": True}))
                       + [{"state": "passed", "signature": sig, "again": True, "policy": {"M": 1}, "bound": True}]})
    assert dryrun.standing("opus") == "held" and dryrun.record_fault("opus") == dryrun.RECORD_ATTEMPT


def test_a_valid_list_has_no_fault():
    for entries in ([], good(), good(again=False), good(again=True, open=[1]), good(again=True, open=[]),
                    good(again=True, open=None), [{"attempt": 4, "state": "lost"}, {"attempt": 9, "state": "withdrawn"}]):
        dryrun.write_meta({"family": "opus", "attempts": entries})
        assert dryrun.record_fault("opus") is None, entries
    assert dryrun.record_fault("sol") is None  # no record yet


# --------------------------------------------------- C4: `--again` waits for the last one sent with `--again`


def test_again_refuses_while_the_last_again_dry_run_is_out(runs, capsys):
    """Round 3's replay: a submitted `--again`, and an older dry run of another launch in its open list that was then
    read as contaminated. The model stands held, and a second `--again` sent another run."""
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "failed", "contaminated": True, "signature": "MOCK-Y"},
        {"attempt": 2, "state": "submitted", "signature": sig, "again": True, "open": [1], "job_id": "MOCK-out"}]})
    before = (dryrun.folder() / "opus.json").read_bytes()
    assert dryrun.standing("opus") == "held"
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 1
    out = capsys.readouterr().out
    assert dryrun.AGAIN_OUT.format(family="opus") in out.splitlines() and runs.cmds == []
    assert (dryrun.folder() / "opus.json").read_bytes() == before
    assert "holding opus" in out  # the hold's own line still shows


def test_again_refuses_while_the_last_again_dry_run_is_out_whatever_the_model_stands(runs, capsys):
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "submitted", "signature": sig, "again": True, "job_id": "MOCK-out"}]})
    assert dryrun.standing("opus") == "live"
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 1
    assert dryrun.AGAIN_OUT.format(family="opus") in capsys.readouterr().out.splitlines() and runs.cmds == []
    m = dryrun.read_meta("opus")
    m["attempts"][0]["state"] = "failed"  # it ends: the next `--again` may go
    dryrun.write_meta(m)
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 0 and len(runs.cmds) == 1


def test_a_plain_dry_run_still_out_does_not_stop_again(runs):
    sig = dryrun.signature("opus")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "failed", "signature": sig}, {"attempt": 2, "state": "failed", "signature": sig},
        {"attempt": 3, "state": "submitted", "signature": "MOCK-Y", "job_id": "MOCK-out"}]})  # fmt: skip
    assert dryrun.main(family="opus", again=True, show=lambda job_id: None) == 0 and len(runs.cmds) == 1
    assert dryrun.read_meta("opus")["attempts"][-1]["open"] == [3]


# --------------------------------------------------------------------- A3: Subfleet's policy reads as strict JSON


@pytest.mark.parametrize(
    "value", ["NaN", "Infinity", "-Infinity", "[1, {\"x\": NaN}]", "1e999", "-1e999", "1" + "0" * 400],
)
def test_a_policy_that_holds_a_value_json_does_not_allow_reads_as_unreadable(value):
    text = json.dumps(POLICY_A)[:-1] + f', "caps": {{"MOCK": {value}}}}}'
    paths.JOBS.parent.mkdir(parents=True, exist_ok=True)
    (paths.JOBS.parent / "policy.json").write_text(text)
    assert dryrun.provider_policy("sol") is None and isinstance(dryrun.signature("sol"), str)
    write_policy(POLICY_A)
    assert dryrun.provider_policy("sol") is not None

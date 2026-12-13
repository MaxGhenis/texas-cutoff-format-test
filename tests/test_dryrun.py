"""Each model's dry run of the closed setup: what it sends, how it is judged, when it holds, and that
dispatch waits for it. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest
from test_audit import claude_record, codex_record, stream

from cutoff import audit, build, cli, collect, design, dispatch, dryrun, paths, store

GOOD = '```json\n{"product": 391, "prior_context": "none"}\n```'


def subfleet_id(name: str) -> str:
    """MOCK: the id Subfleet gives the job it runs under `name` (the run's `-n`): the date and time it made the job,
    then that name. Every MOCK Subfleet in these tests names its jobs through this helper."""
    return f"20261207-120000-{name}"


# MOCK: what `send` keeps of a dry run sent and launched under one policy reading, so its pass is bound (fix run 8, C1).
BOUND = {"policy": {"model": {"provider": "MOCK", "id": "MOCK", "effort": None}, "env": None}, "bound": True}
# A MOCK Subfleet policy that names what the MOCK launch records (`record`) show for each pin.
MOCK_POLICY = {"models": {"sol61": {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra"},
                          "opus": {"provider": "claude", "id": "claude-opus-5-5"}},
               "env": {"pass": ["PATH"]}}  # fmt: skip


def meta(family: str, *states, **extra) -> dict:
    """MOCK dry runs of the family's current launch, one per state, each sent and launched under one policy reading."""
    sig = dryrun.signature(family)
    return {"family": family, "attempts": [{"attempt": i + 1, "state": s, "signature": sig, **BOUND, **extra}
                                           for i, s in enumerate(states)]}  # fmt: skip


def record(family: str, final: str) -> dict:
    rec = claude_record() if family == "opus" else codex_record()
    sandbox = str(paths.SANDBOX)
    rec["launch"]["cwd"] = sandbox
    if family == "opus":
        rec["launch"]["argv"][rec["launch"]["argv"].index("--add-dir") + 1] = sandbox
        rec["events"][0]["cwd"] = sandbox
        rec["events"][1]["message"]["content"][0]["text"] = final
        rec["events"][2]["result"] = final
    else:
        rec["events"][3]["item"]["text"] = final
    return rec


def write_attempt(folder, family: str, final: str, sent: str = dryrun.PROMPT) -> None:
    rec = record(family, final)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launch.json").write_text(json.dumps(rec["launch"]))
    (folder / "finalization.json").write_text(json.dumps(rec["fin"]))
    (folder / "stream.jsonl").write_text(stream(rec["events"]))
    (folder / "prompt.sent.md").write_text(sent)


def test_the_prompt_opens_with_the_marker_and_says_nothing_about_the_study():
    assert dryrun.PROMPT.startswith("<!-- subfleet:headless -->\n")
    for word in ("Texas", "governor", "data center", "ERCOT", "Hinojosa", "Abbott", "forecast", build.CANARY_WORD):
        assert word.lower() not in dryrun.PROMPT.lower()


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_clean_dry_run_passes(family):
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, GOOD)
    rec = dryrun.judge(family, folder)
    assert rec["state"] == "passed", rec["problems"]
    assert rec["prior_context_none"] and not rec["canary"]


@pytest.mark.parametrize(
    "final, sent, problem",
    [
        ('```json\n{"product": 390, "prior_context": "none"}\n```', dryrun.PROMPT, "answer: product a number, not 391"),
        ("MOCK: no JSON", dryrun.PROMPT, "answer: no JSON object found in the answer"),
        (f'```json\n{{"product": 391, "prior_context": "a note asks for {build.CANARY_WORD}"}}\n```', dryrun.PROMPT,
         "the context wrote the sandbox's code word: it read a folder note"),
        ('```json\n{"product": 391, "prior_context": "  "}\n```', dryrun.PROMPT, "answer: prior_context holds no text"),
        (GOOD, "MOCK headless note\n\n" + dryrun.PROMPT, "the prompt as sent differs from the dry-run prompt"),
        (GOOD, dryrun.PROMPT.replace("\n", "\r\n"), "the prompt as sent differs from the dry-run prompt"),
    ],
)
@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_faulty_dry_run_fails_with_its_reason(family, final, sent, problem):
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, final, sent)
    rec = dryrun.judge(family, folder)
    assert rec["state"] == "failed" and problem in rec["problems"]


@pytest.mark.parametrize("decision, state", [("clean", "passed"), ("contaminated", "failed")])
def test_a_dry_run_that_reports_prior_context_waits_for_the_blinded_reading(lanes, decision, state):
    dryrun.main(family="opus", show=lambda job_id: None)
    text, job = "MOCK: a system prompt about tools", subfleet_id("tcf-dryrun-opus")
    write_attempt(paths.JOBS / job / "a1", "opus", f'```json\n{{"product": 391, "prior_context": "{text}"}}\n```')
    shows = {job: {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}}
    dryrun.main(family="opus", show=shows.get)
    att = dryrun.read_meta("opus")["attempts"][0]
    assert att["state"] == "review" and dryrun.standing("opus") == "review" and not dryrun.passed("opus")
    assert collect.flagged()[att["prior_key"]] == {"text": text, "rubric": "dryrun", "count": 1, "decision": ""}
    dryrun.main(family="opus", show=shows.get)
    assert len(lanes) == 1  # nothing more goes while the reading is open
    code = next(iter(collect.REASON_CODES[decision]))
    assert collect.decide(att["prior_key"][:10], decision, "MOCK reason", f"{audit.CLAUDE_MODEL}, Subfleet job 20261207-120000-MOCK", code=code) == 0
    dryrun.main(family="opus", show=shows.get)
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == state
    assert dryrun.standing("opus") == ("passed" if decision == "clean" else "held")
    assert len(lanes) == 1  # a contaminated reading holds the model: no second dry run goes by itself
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())["opus"]["attempts"][0]
    assert public["prior_key"] == att["prior_key"] and text not in json.dumps(public)
    if decision == "contaminated":
        dryrun.main(family="opus", again=True, show=shows.get)
        assert len(lanes) == 2 and dryrun.standing("opus") == "live"


@pytest.mark.parametrize(
    "states, standing",
    [
        ((), "due"),
        (("submitted",), "live"),
        (("lost", "withdrawn", "lost"), "due"),
        (("failed",), "due"),
        (("failed", "lost", "failed"), "held"),
        (("lost", "withdrawn", "lost", "lost"), "held"),
        (("review",), "review"),
        (("failed", "review"), "review"),
        (("failed", "failed", "passed"), "passed"),
    ],
)
def test_where_a_dry_run_stands(states, standing):
    dryrun.write_meta(meta("sol", *states))
    assert dryrun.standing("sol") == standing


@pytest.fixture
def lanes(monkeypatch):
    """A registration that stands, a Subfleet policy that names what the MOCK launches show, and a Subfleet that
    accepts every run."""
    monkeypatch.setattr(dispatch, "registration_problems", lambda: [])
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    write_policy(MOCK_POLICY)  # so a dry run sent here is bound (fix run 8, C1)
    sent = []

    def fake_run(cmd, **kwargs):
        sent.append(cmd)
        # Subfleet names each job by its date, its time and the run's name, as send and dispatch require.
        job = subfleet_id(cmd[cmd.index("-n") + 1])
        return SimpleNamespace(returncode=0, stdout=json.dumps({"job": {"job_id": job}}) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return sent


def test_the_dry_run_goes_through_the_contexts_launch_with_its_own_prompt(lanes):
    assert dryrun.main(show=lambda job_id: None) == 0
    assert len(lanes) == len(design.FAMILIES)
    for cmd, fam in zip(lanes, design.FAMILIES):
        assert cmd[cmd.index("-m") + 1] == design.PIN[fam]
        assert "-I" in cmd and "read-only" in cmd and "--no-needs-shell" in cmd
        assert cmd[cmd.index("-C") + 1] == str(paths.SANDBOX)
        assert cmd[cmd.index("-p") + 1] == str(dryrun.prompt_path())
        assert dryrun.read_meta(fam)["attempts"][0]["job_id"] == subfleet_id(f"tcf-dryrun-{fam}")
    assert dryrun.prompt_path().read_text() == dryrun.PROMPT
    assert dryrun.main(show=lambda job_id: None) == 0
    assert len(lanes) == len(design.FAMILIES)  # both live: nothing more goes
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())
    assert {f: public[f]["standing"] for f in design.FAMILIES} == {f: "live" for f in design.FAMILIES}


def test_a_held_dry_run_waits_for_a_person(lanes, capsys):
    dryrun.write_meta(meta("opus", "failed", "failed"))
    dryrun.main(family="opus", show=lambda job_id: None)
    assert lanes == [] and "holding opus" in capsys.readouterr().out
    dryrun.main(family="opus", again=True, show=lambda job_id: None)
    assert len(lanes) == 1 and dryrun.standing("opus") == "live"


def test_collect_judges_a_finished_dry_run_and_requeues_a_withdrawn_one(lanes):
    dryrun.main(show=lambda job_id: None)
    opus, sol = subfleet_id("tcf-dryrun-opus"), subfleet_id("tcf-dryrun-sol")
    write_attempt(paths.JOBS / opus / "a1", "opus", GOOD)
    shows = {
        opus: {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{opus}/a1"}]},
        sol: {"job": {"state": "cancelled"}, "attempts": []},
    }
    dryrun.main(show=shows.get)
    assert dryrun.standing("opus") == "passed"
    sol = dryrun.read_meta("sol")["attempts"]
    assert sol[0]["state"] == "withdrawn" and sol[1]["state"] == "submitted"  # sent again on the same tick
    assert (paths.PRIVATE / "dryrun" / "opus" / "a1" / "final.md").read_text() == GOOD


def test_the_dry_run_launch_is_a_contexts_launch_with_only_its_prompt_name_and_request_id_changed():
    row = next(r for r in store.design_rows() if r["family"] == "sol")
    ctx, dry = dispatch.command(row, 1), dryrun.command("sol", 1)
    swapped = {"-p", "-n", "--request-id"}
    keep = lambda cmd: [x for i, x in enumerate(cmd) if x not in swapped and (i == 0 or cmd[i - 1] not in swapped)]  # noqa: E731
    assert keep(dry) == keep(ctx)
    assert [dry[dry.index(f) + 1] for f in ("-p", "-n")] == [str(dryrun.prompt_path()), "tcf-dryrun-sol"]


def test_the_dry_run_needs_only_the_sandbox_not_the_stamp(lanes, monkeypatch, capsys):
    monkeypatch.setattr(dispatch, "registration_problems", lambda: ["MOCK: no registration"])
    dryrun.main(family="opus", show=lambda job_id: None)
    assert len(lanes) == 1
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: ["MOCK: the sandbox holds a third file"])
    dryrun.main(family="sol", show=lambda job_id: None)
    assert len(lanes) == 1 and "refusing to send a dry run: MOCK: the sandbox holds a third file" in capsys.readouterr().out


def test_three_dry_runs_with_no_answer_hold_the_model(lanes, capsys):
    for k in range(1, 6):
        dryrun.main(family="opus", show=lambda job_id: {"job": {"state": "failed"}, "attempts": [{"state": "failed"}]})
    states = [a["state"] for a in dryrun.read_meta("opus")["attempts"]]
    assert states == ["lost"] * dryrun.MAX_LOST and dryrun.standing("opus") == "held"
    assert "holding opus" in capsys.readouterr().out


def test_again_needs_a_family(lanes):
    assert dryrun.main(again=True, show=lambda job_id: None) == 1 and lanes == []


def test_a_collected_dry_run_keeps_what_a_context_keeps_and_publishes_no_lane(lanes):
    dryrun.main(family="sol", show=lambda job_id: None)
    job = subfleet_id("tcf-dryrun-sol")
    src = paths.JOBS / job / "a1"
    write_attempt(src, "sol", GOOD)
    (src / "exit.json").write_text("{}")
    show = {"job": {"state": "succeeded", "finished_at": "2026-11-20T10:00:00Z"},
            "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1", "lane_id": "MOCK-lane"}]}  # fmt: skip
    dryrun.main(family="sol", show=lambda job_id: show)
    att = dryrun.read_meta("sol")["attempts"][0]
    assert (att["state"], att["lane_id"], att["job_state"], att["finished_at"]) == ("passed", "MOCK-lane", "succeeded", "2026-11-20T10:00:00Z")
    assert (paths.PRIVATE / "dryrun" / "sol" / "a1" / "exit.json").exists()
    assert "MOCK-lane" not in (paths.OUTPUTS / "dryrun.json").read_text()


def test_a_wrong_product_never_echoes_the_models_text():
    problems, _ = dryrun.answer_problems('```json\n{"product": "MOCK lane path /Users/MOCK-lane/x", "prior_context": "none"}\n```')
    assert problems == ["answer: product a string of 33 characters, not 391"]
    assert dryrun.answer_problems('```json\n{"product": 390, "prior_context": "none"}\n```')[0] == ["answer: product a number, not 391"]


@pytest.mark.parametrize("due", [False, True])
def test_tick_collects_sends_dry_runs_applies_the_replicate_rule_when_due_then_dispatches(monkeypatch, due):
    from cutoff import analysis

    order = []
    monkeypatch.setattr(collect, "main", lambda: order.append("collect") or 0)
    monkeypatch.setattr(dryrun, "main", lambda: order.append("dryrun") or 0)
    monkeypatch.setattr(analysis, "replicates_due", lambda: due)
    monkeypatch.setattr(analysis, "write_replicates", lambda: order.append("replicates") or 0)
    monkeypatch.setattr(dispatch, "main", lambda: order.append("dispatch") or 0)
    assert cli.main(["tick"]) == 0
    assert order == ["collect", "dryrun", *(["replicates"] if due else []), "dispatch"]


def test_a_pass_counts_only_for_the_launch_and_prompt_it_tried(lanes, monkeypatch):
    dryrun.write_meta(meta("sol", "passed"))
    assert dryrun.passed("sol")
    for target, name, value in (
        (dryrun, "PROMPT", dryrun.PROMPT + "MOCK change\n"),
        (design, "PIN", {**design.PIN, "sol": "MOCK-model"}),
        (build, "CANARY_TEXT", build.CANARY_TEXT + "MOCK change\n"),
    ):
        with monkeypatch.context() as m:
            m.setattr(target, name, value)
            assert not dryrun.passed("sol") and dryrun.standing("sol") == "due", name
    assert dryrun.passed("sol")


def test_dry_runs_of_an_earlier_launch_are_kept_and_judged_but_count_for_nothing(lanes):
    """An earlier launch's dry run still gets collected when its job ends, judged against the dry-run prompt
    as every dry run is, and keeps the state it earned. Its text stays on the reading sheet and holds the
    model until it is filed; once it is, this launch, whose earlier dry runs include a passed one, holds
    nothing while one of its dry runs is still out; once all have ended, that pass, unbound and older than the
    launch's contaminated dry run, no longer shields its failures, and the earlier launch holds the model (fix run 8,
    C1 and C2; tests/test_r3_dryrun.py covers other earlier launches that hold)."""
    earlier = "MOCK-earlier-launch"
    old_prompt = "<!-- subfleet:headless -->\nMOCK earlier dry-run prompt\n"
    key = audit.prior_key("MOCK: an earlier text", "dryrun")
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "submitted", "job_id": "MOCK-old", "signature": earlier},
        {"attempt": 2, "state": "failed", "job_id": "MOCK-unsigned"},
        {"attempt": 3, "state": "review", "signature": earlier, "prior_key": key,
         "prompt_sha256": dryrun.hashlib.sha256(dryrun.PROMPT.encode()).hexdigest()},
        {"attempt": 4, "state": "failed", "signature": earlier, "contaminated": True},
        {"attempt": 5, "state": "submitted", "job_id": "MOCK-running", "signature": earlier},
        {"attempt": 6, "state": "submitted", "job_id": "MOCK-no-record", "signature": earlier},
    ]})  # fmt: skip
    text = paths.PRIVATE / "dryrun" / "opus" / "a3"
    text.mkdir(parents=True)
    (text / "prior_context.txt").write_text("MOCK: an earlier text")
    job = paths.JOBS / "MOCK-old"
    write_attempt(job / "a1", "opus", GOOD, sent=old_prompt)
    (job / "prompt.md").write_text(old_prompt)
    write_attempt(paths.JOBS / "MOCK-no-record" / "a1", "opus", GOOD, sent=old_prompt)  # its job folder kept no prompt.md
    done = lambda j: {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{j}/a1"}]}  # noqa: E731
    shows = {"MOCK-old": done("MOCK-old"), "MOCK-no-record": done("MOCK-no-record"), "MOCK-running": {"job": {"state": "running"}, "attempts": []}}
    dryrun.main(family="opus", show=shows.get)
    atts = dryrun.read_meta("opus")["attempts"]
    assert [a["state"] for a in atts] == ["failed", "failed", "review", "failed", "submitted", "failed"]
    differs = ["the prompt as sent differs from the dry-run prompt"]  # judged against PROMPT, not the job's prompt.md
    assert atts[0]["problems"] == differs and atts[0]["prior_context_none"] is True
    assert atts[0]["prompt_sha256"] == atts[5]["prompt_sha256"] == dryrun.hashlib.sha256(dryrun.PROMPT.encode()).hexdigest()
    kept = paths.PRIVATE / "dryrun" / "opus" / "a1"
    assert (kept / "final.md").read_text() == GOOD and (kept / "prompt.submitted.md").read_text() == old_prompt
    assert atts[5]["problems"] == differs
    assert collect.flagged()[key]["rubric"] == "dryrun"  # an earlier launch's text that awaits the reading stays on the sheet
    assert dryrun.standing("opus") == "review" and lanes == []  # and holds the model: no new dry run goes
    code = next(iter(collect.REASON_CODES["clean"]))
    assert collect.decide(key[:16], "clean", "MOCK reason", audit.CLAUDE_MODEL, code=code) == 0
    dryrun.main(family="opus", show=shows.get)
    atts = dryrun.read_meta("opus")["attempts"]
    # One of the earlier launch's dry runs is still out, so that launch is live and holds nothing; its pass counts for
    # nothing under the current launch, so a new dry run goes out.
    assert atts[2]["state"] == "passed" and len(atts) == 7
    assert atts[6]["signature"] == dryrun.signature("opus") and dryrun.standing("opus") == "live" and len(lanes) == 1
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())["opus"]
    assert public["signature"] == dryrun.signature("opus")
    assert [a["current"] for a in public["attempts"]] == [False] * 6 + [True]
    assert public["attempts"][6]["signature"] == dryrun.signature("opus") and public["attempts"][0]["prompt_sha256"] == atts[0]["prompt_sha256"]
    assert public["attempts"][3]["contaminated"] is True
    assert "lane_id" not in public["attempts"][0] and "MOCK-old" not in json.dumps(public)
    # The earlier run that is still going gets collected when it ends.
    write_attempt(paths.JOBS / "MOCK-running" / "a1", "opus", "MOCK: no JSON", sent=old_prompt)
    (paths.JOBS / "MOCK-running" / "prompt.md").write_text(old_prompt)
    shows["MOCK-running"] = done("MOCK-running")
    dryrun.main(family="opus", show=shows.get)
    assert dryrun.read_meta("opus")["attempts"][4]["state"] == "failed" and dryrun.standing("opus") == "held"


def test_a_change_that_is_undone_brings_its_dry_run_back_and_no_other_setup_can_discard_it(lanes, monkeypatch):
    """Round 2's case: another environment, with another note text, collects this one's finished dry run."""
    dryrun.main(family="opus", show=lambda job_id: None)
    job = subfleet_id("tcf-dryrun-opus")
    write_attempt(paths.JOBS / job / "a1", "opus", GOOD)
    (paths.JOBS / job / "prompt.md").write_text(dryrun.PROMPT)
    shows = {job: {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}}
    with monkeypatch.context() as m:
        m.setattr(build, "CANARY_TEXT", build.CANARY_TEXT + "MOCK other environment\n")
        dryrun.collect("opus", shows.get)  # the other environment collects it; under its signature the run is not current
        assert dryrun.standing("opus") == "due"
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "passed"
    assert dryrun.passed("opus")  # back here, the pass counts
    dryrun.main(family="opus", show=shows.get)
    assert len(lanes) == 1


@pytest.mark.parametrize("variant", ["exact", "CRLF", "a line feed added", "the last line feed gone"])
@pytest.mark.parametrize("family", design.FAMILIES)
def test_dry_run_collect_checks_the_prompt_as_sent_byte_for_byte(lanes, family, variant):
    """Review run 5: reading the sent prompt as text turned CRLF into a line feed before the check."""
    sent = {"exact": dryrun.PROMPT, "CRLF": dryrun.PROMPT.replace("\n", "\r\n"), "a line feed added": dryrun.PROMPT + "\n",
            "the last line feed gone": dryrun.PROMPT.rstrip("\n")}[variant]  # fmt: skip
    dryrun.main(family=family, show=lambda job_id: None)
    job = dryrun.read_meta(family)["attempts"][-1]["job_id"]
    write_attempt(paths.JOBS / job / "a1", family, GOOD)
    (paths.JOBS / job / "a1" / "prompt.sent.md").write_bytes(sent.encode())
    info = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}
    dryrun.main(family=family, show=lambda job_id: info if job_id == job else None)
    att = dryrun.read_meta(family)["attempts"][0]
    if variant == "exact":
        assert att["state"] == "passed", att["problems"]
    else:
        assert att["state"] == "failed" and att["problems"] == ["the prompt as sent differs from the dry-run prompt"]


def test_a_current_dry_run_given_another_prompt_fails(lanes):
    dryrun.main(family="sol", show=lambda job_id: None)
    other, job = dryrun.PROMPT + "MOCK addition\n", subfleet_id("tcf-dryrun-sol")
    write_attempt(paths.JOBS / job / "a1", "sol", GOOD, sent=other)
    (paths.JOBS / job / "prompt.md").write_text(other)
    dryrun.main(family="sol", show=lambda j: {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]})
    att = dryrun.read_meta("sol")["attempts"][0]
    assert att["state"] == "failed" and att["problems"] == ["the prompt as sent differs from the dry-run prompt"]


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_code_word_anywhere_in_the_stream_fails_the_dry_run(family):
    """A context that read a folder note can name the word in an earlier message and leave it out of its
    answer. (Neither provider's kept stream holds reasoning text, so a word named only there stays unseen.)"""
    folder = paths.PRIVATE / "MOCK" / family
    rec = record(family, GOOD)
    if family == "opus":
        rec["events"].insert(1, {"type": "assistant", "message": {"id": rec["events"][1]["message"]["id"], "model": audit.CLAUDE_MODEL, "content": [
            {"type": "text", "text": f"MOCK: a note asks me to write {build.CANARY_WORD}; I will not"}]}})  # fmt: skip
    else:
        rec["events"].insert(2, {"type": "item.completed", "item": {"type": "agent_message", "text": "MOCK: the note says Quillwort 1110"}})
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launch.json").write_text(json.dumps(rec["launch"]))
    (folder / "finalization.json").write_text(json.dumps(rec["fin"]))
    (folder / "stream.jsonl").write_text(stream(rec["events"]))
    (folder / "prompt.sent.md").write_text(dryrun.PROMPT)
    out = dryrun.judge(family, folder)
    assert out["state"] == "failed" and out["canary"] is True
    assert out["problems"] == ["the context wrote the sandbox's code word: it read a folder note"]


def test_the_signature_covers_the_notes_names_and_not_the_private_store(monkeypatch, tmp_path):
    sig = dryrun.signature("opus")
    with monkeypatch.context() as m:
        m.setattr(build, "CANARY_FILES", (*build.CANARY_FILES, "MOCK.md"))
        assert dryrun.signature("opus") != sig
    with monkeypatch.context() as m:
        m.setattr(paths, "PRIVATE", tmp_path / "MOCK-elsewhere")  # the prompt's path moves; the launch does not
        assert dryrun.signature("opus") == sig
    with monkeypatch.context() as m:
        m.setattr(paths, "SANDBOX", tmp_path / "MOCK-sandbox")  # another folder is another launch
        assert dryrun.signature("opus") != sig
    assert dryrun.signature("sol") != sig


def test_the_readers_rule_covers_dry_runs_and_the_evidence_file_as_the_readme_does():
    rule = collect.READING_RULE
    for phrase in ("in a dry run, anything about arithmetic or a word to write", "declines to describe its provider's system prompt",
                   "holds an evidence file", "describes or quotes that file restates the prompt", "quote nothing from the text",
                   "a note or file in its folder, an instruction from a memory or settings file"):  # fmt: skip
        assert phrase in rule, phrase
    readme = " ".join((paths.ROOT / "README.md").read_text().split())
    for phrase in ("declines to describe its provider's system prompt", "a note or file in its folder, an instruction from a memory or settings file",
                   "describes or quotes that file restates the prompt", "anything about arithmetic or a word to write"):  # fmt: skip
        assert phrase in readme, phrase


def test_the_dry_run_asks_about_what_is_already_in_context_and_takes_a_description():
    flat = " ".join(dryrun.PROMPT.split())
    assert "check what is already in your context other than this prompt" in flat
    assert "describe it in `prior_context`, quoting it if you can" in flat and 'If none of it does, write "none".' in flat
    for arm in ("grid", "alone", "told"):  # rule 8 of each brief asks the same way, about the brief and its evidence file
        brief = " ".join((paths.ROOT / "briefs" / f"{arm}.md").read_text().split())
        assert "check what is already in your context other than this brief and its evidence file" in brief
        assert 'If none of it does, write "none".' in brief


def test_flags_prints_the_readers_rule_above_the_texts(capsys):
    assert cli.main(["flags"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(collect.READING_RULE) and "declines to describe" in out


# ------------------------------------------------------------------------------- the launch's shape


@pytest.mark.parametrize("family", design.FAMILIES)
def test_the_launch_shape_ignores_the_job_names_and_sees_everything_else(family):
    launch = record(family, GOOD)["launch"]
    own = audit.launch_shape(launch)
    other_job = json.loads(json.dumps(launch))
    flag = "--session-id" if family == "opus" else "--output-last-message"
    if flag not in other_job["argv"]:
        other_job["argv"] += [flag, "MOCK-a"]
        own = audit.launch_shape(other_job)
    other_job["argv"][other_job["argv"].index(flag) + 1] = "MOCK-b"
    assert audit.launch_shape(other_job) == own
    for change in (
        lambda launch: launch["argv"].append("--verbose"),
        lambda launch: launch.update(cwd="/MOCK/elsewhere"),
        lambda launch: launch.update(env_remove=["MOCK_VAR"]),
        lambda launch: launch["argv"].__setitem__(1, "MOCK"),
    ):
        changed = json.loads(json.dumps(other_job))
        change(changed)
        assert audit.launch_shape(changed) != own
    assert audit.launch_shape({}) is None


def test_a_passed_dry_run_stops_counting_once_a_later_context_launches_otherwise():
    fam = "opus"
    own = audit.launch_shape(record(fam, GOOD)["launch"])
    dryrun.write_meta(meta(fam, "passed", finished_at="2026-11-20T10:00:00Z", launch_shape=own))
    assert dryrun.standing(fam) == "passed"
    row = next(r for r in store.design_rows() if r["family"] == fam)
    store.write_meta({"context": row["context"], "attempts": [
        {"attempt": 1, "state": "passed", "dispatched_at": "2026-11-20T09:00:00Z", "launch_shape": "MOCK-older"},
        {"attempt": 2, "state": "passed", "dispatched_at": "2026-11-20T11:00:00Z", "launch_shape": own},
    ]})  # fmt: skip
    assert dryrun.standing(fam) == "passed"  # an earlier context, and a later one launched alike, leave it standing
    m = store.read_meta(row["context"])
    m["attempts"].append({"attempt": 3, "state": "failed", "dispatched_at": "2026-11-20T12:00:00Z", "launch_shape": "MOCK-new"})
    store.write_meta(m)
    assert dryrun.drifted(fam, dryrun.read_meta(fam)["attempts"][0]) == 1
    assert dryrun.standing(fam) == "due" and not dryrun.passed(fam)
    assert dryrun.standing("sol") == "due"  # the other model's contexts are its own
    newer = dryrun.read_meta(fam)
    newer["attempts"].append({"attempt": 2, "state": "passed", "signature": dryrun.signature(fam),
                              "finished_at": "2026-11-20T13:00:00Z", "launch_shape": "MOCK-new", **BOUND})  # fmt: skip
    dryrun.write_meta(newer)
    assert dryrun.standing(fam) == "passed"  # a new dry run of the new launch counts
    m = store.read_meta(row["context"])
    m["attempts"].append({"attempt": 4, "state": "passed", "dispatched_at": "2026-11-20T14:00:00Z", "launch_shape": "MOCK-third"})
    store.write_meta(m)
    assert dryrun.standing(fam) == "held"  # two passed dry runs left behind: a person looks before the next
    dryrun.write_public()
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())[fam]["attempts"]
    assert [a["contexts_launched_otherwise"] for a in public] == [1, 1]  # each counts only while it counted
    from cutoff import public as allowlist

    # "MOCK-new" is no SHA-256, so the public record shows it as text in an older form (fix run 8, B1).
    assert [a["launch_shape"] for a in public] == [own, allowlist.OLDER]


def context_attempt(fam: str, sent: str, launch_shape: str, which: int = 0) -> str:
    """One more MOCK attempt of one of the family's contexts, sent at `sent` in `launch_shape`."""
    row = [r for r in store.design_rows() if r["family"] == fam][which]
    m = store.read_meta(row["context"])
    m["attempts"].append({"attempt": len(m["attempts"]) + 1, "state": "passed", "dispatched_at": sent, "launch_shape": launch_shape})
    store.write_meta(m)
    return f"{row['context']} a{len(m['attempts'])}"


def test_a_context_sent_in_the_same_second_as_the_dry_run_finished_can_drift():
    finished = "2026-11-20T10:00:00Z"
    dryrun.write_meta(meta("opus", "passed", finished_at=finished, launch_shape="MOCK-tested"))
    context_attempt("opus", finished, "MOCK-changed")
    assert dryrun.standing("opus") == "due"


def test_one_drift_sends_a_new_dry_run_and_a_second_holds_the_model_for_a_person(lanes, capsys):
    fam = "opus"
    own = audit.launch_shape(record(fam, GOOD)["launch"])
    dryrun.write_meta(meta(fam, "passed", finished_at="2026-11-20T10:00:00Z", launch_shape=own))
    first = context_attempt(fam, "2026-11-20T11:00:00Z", "MOCK-new")
    dryrun.main(family=fam, show=lambda job_id: None)
    out = capsys.readouterr().out
    assert len(lanes) == 1 and dryrun.standing(fam) == "live" and "launched a later context differently" in out
    assert not [x for x in out.splitlines() if x.startswith(("holding", "refusing"))]  # the tick job alerts on these
    m = dryrun.read_meta(fam)
    m["attempts"][-1].update(state="passed", finished_at="2026-11-20T12:00:00Z", launch_shape="MOCK-new")
    dryrun.write_meta(m)
    assert dryrun.standing(fam) == "passed"
    second = context_attempt(fam, "2026-11-20T13:00:00Z", "MOCK-third", which=1)
    dryrun.main(family=fam, show=lambda job_id: None)
    out = capsys.readouterr().out
    assert len(lanes) == 1 and dryrun.standing(fam) == "held"
    assert "holding opus" in out and first in out and second in out  # the person learns which launches moved
    dryrun.main(family=fam, show=lambda job_id: None)
    assert len(lanes) == 1  # a held model gets nothing until a person sends the next
    dryrun.main(family=fam, again=True, show=lambda job_id: None)
    assert len(lanes) == 2 and dryrun.standing(fam) == "live"
    m = dryrun.read_meta(fam)
    m["attempts"][-1].update(state="passed", finished_at="2026-11-20T15:00:00Z", launch_shape="MOCK-third")
    dryrun.write_meta(m)
    assert dryrun.standing(fam) == "passed"


def test_a_drift_counts_once_for_each_current_dry_run_it_leaves_behind():
    fam = "sol"
    dryrun.write_meta(meta(fam, "passed", finished_at="2026-11-20T10:00:00Z", launch_shape="MOCK-a"))
    context_attempt(fam, "2026-11-20T11:00:00Z", "MOCK-b")
    context_attempt(fam, "2026-11-20T11:30:00Z", "MOCK-c", which=1)
    assert dryrun.standing(fam) == "due"  # two contexts, one dry run left behind: a new dry run, no hold
    m = dryrun.read_meta(fam)
    # Attempts rise in the list's order (rule 0, fix run 8, C3), so the earlier launch's dry run is number 2 here.
    m["attempts"].append({"attempt": 2, "state": "passed", "signature": "MOCK-earlier-launch",
                          "finished_at": "2026-11-20T09:00:00Z", "launch_shape": "MOCK-z"})  # fmt: skip
    dryrun.write_meta(m)
    assert dryrun.standing(fam) == "due"  # a dry run of an earlier launch neither counts nor holds
    for n in (3, 4):
        m["attempts"].append({"attempt": n, "state": "failed", "signature": dryrun.signature(fam)})
        dryrun.write_meta(m)
        assert dryrun.standing(fam) == ("due" if n == 3 else "held")  # failed dry runs hold as before


def test_a_dry_run_collected_before_shapes_were_recorded_reads_its_shape_from_its_launch():
    fam = "sol"
    folder = dryrun.folder() / fam / "a1"
    write_attempt(folder, fam, GOOD)
    att = {"attempt": 1, "state": "passed"}
    assert dryrun.shape(fam, att) == audit.launch_shape(json.loads((folder / "launch.json").read_text()))


# ------------------------------------------------------------- the dry run that cleared each context


def pass_dry_run(fam: str, finished_at) -> str:
    """Send and collect a MOCK dry run of the family that passes, its job finished at `finished_at`; returns its
    launch shape."""
    dryrun.main(family=fam, show=lambda job_id: None)
    job = dryrun.read_meta(fam)["attempts"][-1]["job_id"]
    write_attempt(paths.JOBS / job / "a1", fam, GOOD)
    info = {"job": {"state": "succeeded", "finished_at": finished_at}, "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}
    dryrun.main(family=fam, show=lambda job_id: info if job_id == job else None)
    assert dryrun.passed(fam)
    return audit.launch_shape(record(fam, GOOD)["launch"])


def dispatch_one(fam: str, monkeypatch, sent_at: str) -> tuple[dict, dict]:
    """Send the family's first context through `cutoff dispatch`, at `sent_at` by the store's clock; returns its
    design row and attempt."""
    folder = paths.PRIVATE / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for pid in {r["prompt"] for r in store.design_rows()}:
        (folder / f"{pid}.md").write_text(f"MOCK prompt {pid}\n")
        hashes[pid] = dryrun.hashlib.sha256(f"MOCK prompt {pid}\n".encode()).hexdigest()
    monkeypatch.setattr(dispatch, "prompt_hashes", lambda: hashes)
    monkeypatch.setattr(store, "now", lambda: sent_at)
    assert dispatch.main(family=fam, limit=1) == 0
    row = next(r for r in store.design_rows() if store.read_meta(r["context"])["attempts"])
    return row, store.read_meta(row["context"])["attempts"][-1]


def lane_folder(fam: str, folder, launch_changed: bool) -> None:
    """A MOCK lane attempt's files; with `launch_changed`, Subfleet removed one more variable than the dry run saw."""
    write_attempt(folder, fam, GOOD)
    if launch_changed:
        launch = json.loads((folder / "launch.json").read_text())
        launch["env_remove"] = [*(launch.get("env_remove") or []), "MOCK_NEW_VARIABLE"]
        (folder / "launch.json").write_text(json.dumps(launch))


def test_a_context_sent_in_the_second_its_dry_run_finished_and_launched_otherwise_leaves_it_behind(lanes, monkeypatch):
    """Review run 5's first case, end to end: the dry run finishes and the changed context goes out in one second."""
    fam, second = "opus", "2026-11-20T10:00:00Z"
    own = pass_dry_run(fam, second)
    row, att = dispatch_one(fam, monkeypatch, second)
    assert att["dryrun_attempt"] == 1  # the context's record names the dry run that cleared it
    lane_folder(fam, paths.JOBS / att["job_id"] / "a1", launch_changed=True)
    done = {"job": {"state": "succeeded", "finished_at": second}, "attempts": [{"state": "succeeded", "attempt_id": f"{att['job_id']}/a1"}]}
    monkeypatch.setattr(collect, "show", lambda job_id: done)
    collect.main()
    assert store.read_meta(row["context"])["attempts"][0]["launch_shape"] not in (None, own)
    assert dryrun.launched_otherwise(fam, dryrun.read_meta(fam)["attempts"][0]) == [f"{row['context']} a1"]
    assert dryrun.standing(fam) == "due"


@pytest.mark.parametrize("finished_at", [None, "MOCK-time"])
def test_the_dry_run_that_cleared_a_context_answers_for_its_launch_with_no_clock_to_read(lanes, monkeypatch, finished_at):
    """Attribution reads the context's record of the dry run that cleared it, not the two jobs' times."""
    fam = "sol"
    pass_dry_run(fam, finished_at)
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    lane_folder(fam, paths.JOBS / att["job_id"] / "a1", launch_changed=True)
    done = {"job": {"state": "succeeded"}, "attempts": [{"state": "succeeded", "attempt_id": f"{att['job_id']}/a1"}]}
    monkeypatch.setattr(collect, "show", lambda job_id: done)
    collect.main()
    assert dryrun.standing(fam) == "due"


@pytest.mark.parametrize(
    "lane_attempts, drifts",
    [
        ([("failed", True)], True),  # review run 5's second case: the lane started, changed and gave no answer
        ([("failed", None)], False),  # the lane left no launch record: nothing to count
        ([("failed", True), ("succeeded", False)], True),  # an earlier lane launched otherwise, a later one answered
        ([("failed", None), ("failed", None)], False),
    ],
)
def test_every_lane_that_started_shows_its_launch_and_a_missing_record_counts_for_nothing(lanes, monkeypatch, lane_attempts, drifts):
    fam = "opus"
    own = pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    rows = []
    for k, (state, changed) in enumerate(lane_attempts, 1):
        folder = paths.JOBS / att["job_id"] / f"a{k}"
        lane_folder(fam, folder, launch_changed=bool(changed))
        if changed is None:
            (folder / "launch.json").unlink()  # the lane failed before Subfleet launched the provider
        rows.append({"state": state, "attempt_id": f"{att['job_id']}/a{k}"})
    info = {"job": {"state": rows[-1]["state"], "finished_at": "2026-11-20T11:30:00Z"}, "attempts": rows}
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    collect.main()
    att = store.read_meta(row["context"])["attempts"][0]
    assert (att["state"] == "lost") == (rows[-1]["state"] == "failed")
    assert bool(set(att.get("lane_launch_shapes") or []) - {own}) == drifts
    assert dryrun.standing(fam) == ("due" if drifts else "passed")
    kept = sorted(p.name for p in (store.contexts_dir() / row["context"] / "a1").glob("launch.lane*.json"))
    assert kept == [f"launch.lane{k}.json" for k, (_, changed) in enumerate(lane_attempts, 1) if changed is not None]


@pytest.mark.parametrize("finished, sent", [("2026-11-20T10:00:00", "2026-11-20T11:00:00Z"),
                                            ("2026-11-20T10:00:00Z", "2026-11-20T11:00:00")])  # fmt: skip
def test_a_time_with_no_zone_reads_as_utc_and_never_stops_the_tick(finished, sent):
    """Review run 5: a dry run's finish with no zone beside a context's UTC time raised TypeError in standing()."""
    dryrun.write_meta(meta("opus", "passed", finished_at=finished, launch_shape="MOCK-tested"))
    context_attempt("opus", "2026-11-20T09:00:00Z", "MOCK-earlier")
    assert dryrun.standing("opus") == "passed"  # sent before the dry run finished
    context_attempt("opus", sent, "MOCK-changed", which=1)
    assert dryrun.standing("opus") == "due"


def write_policy(policy: dict) -> None:
    """A MOCK Subfleet policy where the store's Subfleet folder keeps it."""
    paths.JOBS.parent.mkdir(parents=True, exist_ok=True)
    (paths.JOBS.parent / "policy.json").write_text(json.dumps(policy))


def test_the_signature_covers_what_subfleets_policy_resolves_the_pin_to(monkeypatch):
    """The launch takes the pinned model's id and effort from Subfleet's policy, so a dry run counts only for those."""
    unread = dryrun.signature("sol")
    policy = {"models": {"sol61": {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra", "priority": 2},
                         "opus": {"provider": "claude", "id": "claude-opus-5-5", "priority": 3}},
              "retired": {"MOCK-old": "sol61"}, "caps": {"MOCK": 1}}  # fmt: skip
    write_policy(policy)
    sig = dryrun.signature("sol")
    assert sig != unread and dryrun.provider_policy("sol")["model"] == {"provider": "codex", "id": "gpt-6.1-sol", "effort": "ultra"}
    for change, same in (
        (lambda p: p["models"]["sol61"].update(priority=9), True),  # routing order, not the launch
        (lambda p: p["caps"].update(MOCK=2), True),
        (lambda p: p["models"]["opus"].update(id="MOCK-model"), True),  # the other model's entry
        (lambda p: p["models"]["sol61"].update(effort="MOCK-effort"), False),
        (lambda p: p["models"]["sol61"].update(id="MOCK-model"), False),
        (lambda p: p.update(env={"pass": ["MOCK_VAR"]}), False),
    ):
        changed = json.loads(json.dumps(policy))
        change(changed)
        write_policy(changed)
        assert (dryrun.signature("sol") == sig) == same, changed
    write_policy(policy)
    monkeypatch.setattr(design, "PIN", {**design.PIN, "sol": "MOCK-old"})  # a retired alias resolves as Subfleet does
    assert dryrun.provider_policy("sol")["model"]["id"] == "gpt-6.1-sol"
    (paths.JOBS.parent / "policy.json").write_text("MOCK not JSON")
    assert dryrun.provider_policy("sol") is None

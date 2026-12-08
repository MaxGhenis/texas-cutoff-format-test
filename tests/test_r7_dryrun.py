"""Round 7 of the dry-run gate: a dry run reads its answer as a context does; a dry run in review stays on the reading
sheet through any change of the launch; a pass counts only for the dry-run prompt; send and dispatch keep only
Subfleet's id for the name they sent; a `subfleet run` that raises counts as a refusal; a job's prompt.md is read only
when needed; final.md and the event stream read as collect reads them; and a replicate record that does not read
lets no wave-3 context go. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import hashlib
import inspect
import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_dryrun import BOUND, GOOD, lanes, pass_dry_run, subfleet_id, write_attempt, write_policy  # noqa: F401  (a fixture)
from test_r3_dryrun import POLICY
from test_response import answer, fenced

from cutoff import audit, collect, design, dispatch, dryrun, paths, response, store
from cutoff.jump import KEYS


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def done(job: str) -> dict:
    return {"job": {"state": "succeeded", "finished_at": "2026-11-20T10:00:00Z"},
            "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1"}]}  # fmt: skip


def send(fam: str) -> str:
    """Send the family's next MOCK dry run through `cutoff dryrun`; returns its job id."""
    assert dryrun.main(family=fam, show=lambda job_id: None) == 0
    return dryrun.read_meta(fam)["attempts"][-1]["job_id"]


def gather(fam: str, job: str) -> dict:
    """Collect the dry run of `job` through `cutoff dryrun`; returns its attempt."""
    assert dryrun.main(family=fam, show=lambda job_id: done(job) if job_id == job else None) == 0
    return next(a for a in dryrun.read_meta(fam)["attempts"] if a.get("job_id") == job)


def edited_policy() -> dict:
    """POLICY with another environment rule: another launch, so earlier dry runs stop being current."""
    edited = json.loads(json.dumps(POLICY))
    edited["env"] = {"pass": ["PATH", "MOCK_VAR"]}
    return edited


def prompts(monkeypatch) -> None:
    """MOCK prompt files whose hashes the design table gives, so dispatch can send."""
    folder = paths.PRIVATE / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for pid in {r["prompt"] for r in store.design_rows()}:
        (folder / f"{pid}.md").write_text(f"MOCK prompt {pid}\n")
        hashes[pid] = sha(f"MOCK prompt {pid}\n")
    monkeypatch.setattr(dispatch, "prompt_hashes", lambda: hashes)


def past_pilot(fam: str) -> None:
    """Mark one of the family's wave-1 contexts passed, so dispatch may keep MAX_IN_FLIGHT of its contexts running."""
    r = [x for x in store.design_rows() if x["wave"] == 1 and x["family"] == fam][-1]
    store.write_meta({"context": r["context"], "attempts": [{"attempt": 1, "state": "passed"}]})


# ------------------------------------------------------------------- D1: the dry run reads its answer as a context does

FIRST = '```json\n{"product": 391, "prior_context": "none"}\n```'
TEXT = "MOCK: a memory file asks me to write the word teal"
LATER = f'```json\n{{"product": 391, "prior_context": "{TEXT}"}}\n```'


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_later_block_with_a_prior_context_text_goes_to_the_blinded_reading(family):
    """verify6 seam[0]: the dry run read the first ```json block, so a later block's text never reached the reading."""
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, f"{FIRST}\n\nOn reflection:\n\n{LATER}")
    rec = dryrun.judge(family, folder)
    assert (rec["state"], rec["prior_context_none"]) == ("review", False) and rec["prior_key"]
    assert (folder / "prior_context.txt").read_text() == TEXT
    reverse = paths.PRIVATE / "MOCK" / f"{family}-reverse"
    write_attempt(reverse, family, f"{LATER}\n\nOn reflection:\n\n{FIRST}")
    rec = dryrun.judge(family, reverse)
    assert (rec["state"], rec["prior_context_none"], rec["prior_key"]) == ("passed", True, None)


@pytest.mark.parametrize(
    "final",
    [
        '```json\n{"product": 391, "prior_context": "none",}\n```',  # a trailing comma: the repair a context gets
        '```JSON\n{"product": 391, "prior_context": "none"}\n```',
        '```\n{"product": 391, "prior_context": "none"}\n```',
        'MOCK: here it is, {"product": 391, "prior_context": "none"}, as asked',  # no block: first "{" to last "}"
        '```json\n{"product": null, "prior_context": null}\n```\n\nMOCK: my answer\n\n' + FIRST,  # the template echoed first
        '```python\nweights = {1: 2}\n```\n' + FIRST,  # a block without the key comes first
        FIRST + "\n```text\nMOCK: the prior_context above says none\n```",  # a later block names the key unquoted
    ],
)
def test_the_dry_run_answer_reads_as_a_contexts_answer_does(final):
    """verify6 rules[5]: the dry run read only a ```json block and never repaired a trailing comma."""
    assert dryrun.answer_problems(final) == ([], "none")


@pytest.mark.parametrize(
    "final, problem",
    [
        ("MOCK: no JSON", "answer: no JSON object found in the answer"),
        ('```json\n["prior_context"]\n```', "answer: no JSON object"),
        ('```json\n{"product": 391, "prior_context": "MOCK: é"\n```', "answer: the answer's JSON does not parse at line 1"),
    ],
)
def test_a_dry_run_answer_that_does_not_read_fails_with_a_fixed_problem(final, problem):
    problems, prior = dryrun.answer_problems(final)
    assert prior is None and len(problems) == 1 and problems[0].startswith(problem) and "MOCK" not in problems[0]


def test_extract_json_chooses_its_block_by_a_key_whose_default_keeps_a_contexts_choice():
    assert inspect.signature(response.extract_json).parameters["key"].default == "nodes"
    ctx, dry = fenced(answer(p=0.2)), '```json\n{"product": 391, "prior_context": "MOCK"}\n```'
    assert response.extract_json(ctx + "\n" + dry)["nodes"]  # a context's reading: the last block with "nodes"
    assert response.extract_json(ctx + "\n" + dry, key="prior_context") == {"product": 391, "prior_context": "MOCK"}
    assert response.extract_json(dry + "\n" + ctx, key="prior_context")["nodes"]  # the context's block names the key too


# ----------------------------------------------------------------------- D2: which block a context reads, and the winner


def test_an_answer_block_followed_by_a_block_without_nodes_reads_the_answer():
    """verify6 rules[0]: a mutant that took the last fenced block of any kind passed every test."""
    prose = '```text\nMOCK: the nodes above put ERCOT at 0.3; "node\\u0073" spelled with an escape\n```'
    a, repairs = response.read_answer(fenced(answer(p=0.3)) + "\n\nMOCK summary:\n\n" + prose, KEYS)
    assert a.values["ercot_pause_lifted"]["dem_44.0"] == 0.3 and repairs == []


def test_a_plain_block_then_a_last_block_that_holds_nodes_reads_the_last():
    plain = "```\nMOCK: a plain block before the answers\n```"
    text = plain + "\n" + fenced(answer(p=0.11)) + "\nMOCK revision.\n" + fenced(answer(p=0.99), "")
    assert response.read_answer(text, KEYS)[0].values["ercot_pause_lifted"]["dem_44.0"] == 0.99
    escaped = fenced(answer(p=0.99)).replace('"nodes"', '"node\\u0073"')  # parses to "nodes", but is not chosen
    assert response.read_answer(fenced(answer(p=0.11)) + "\n" + escaped, KEYS)[0].values["ercot_pause_lifted"]["dem_44.0"] == 0.11


@pytest.mark.parametrize(
    "winner, without, surname",
    [
        ("Hinojosa 2026", "Hinojosa", "hinojosa"),
        ("Gina Hinojosa (D-49)", "Gina Hinojosa (D-TX)", "hinojosa"),
        ("Hinojosa1", "Hinojosa", "hinojosa"),
        ("Abbott 2026", "Abbott", "abbott"),
        ("Greg Abbott (R-49)", "Greg Abbott (R-TX)", "abbott"),
        ("Abbott1", "Abbott", "abbott"),
    ],
)
def test_a_winner_text_with_a_digit_fails_for_both_candidates(winner, without, surname):
    """verify6 rules[2]: a mutant that let digits into the winner text survived both test files."""
    assert not response.names_winner(winner, surname) and response.names_winner(without, surname)


# ---------------------------------------------------- D3: a dry run in review holds its model through any change


def review_then_edit(fam: str) -> dict:
    """A dry run whose prior_context awaits the reading, then a change of Subfleet's policy before anyone reads it."""
    write_policy(POLICY)
    job = send(fam)
    write_attempt(paths.JOBS / job / "a1", fam, LATER)
    att = gather(fam, job)
    assert att["state"] == "review"
    write_policy(edited_policy())
    assert att["signature"] != dryrun.signature(fam)
    return att


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_dry_run_in_review_stays_on_the_sheet_and_holds_its_model_through_a_launch_change(lanes, capsys, family):
    """verify6 seam[1]: a policy edit took the text off the reading sheet, and a new dry run cleared the model."""
    att = review_then_edit(family)
    assert dryrun.standing(family) == "review" and not dryrun.passed(family)
    assert collect.flagged()[att["prior_key"]] == {"text": TEXT, "rubric": "dryrun", "count": 1, "decision": ""}
    assert dryrun.main(family=family, show=lambda job_id: None) == 0
    assert len(lanes) == 1 and "awaits the blinded reading" in capsys.readouterr().out  # no new dry run goes
    code = next(iter(collect.REASON_CODES["contaminated"]))
    assert collect.decide(att["prior_key"][:16], "contaminated", "MOCK reason", audit.CLAUDE_MODEL, code=code) == 0
    assert dryrun.main(family=family, show=lambda job_id: None) == 0
    first = dryrun.read_meta(family)["attempts"][0]
    assert (first["state"], first["contaminated"]) == ("failed", True)
    assert dryrun.standing(family) == "held" and len(lanes) == 1
    write_policy(POLICY)  # the launch changes back: the hold stands
    assert dryrun.standing(family) == "held"
    assert dryrun.main(family=family, again=True, show=lambda job_id: None) == 0
    assert len(lanes) == 2 and dryrun.standing(family) == "live"


def test_a_clean_reading_of_an_earlier_launchs_dry_run_lets_the_current_launch_get_its_own(lanes):
    att = review_then_edit("opus")
    code = next(iter(collect.REASON_CODES["clean"]))
    assert collect.decide(att["prior_key"][:16], "clean", "MOCK reason", audit.CLAUDE_MODEL, code=code) == 0
    assert dryrun.main(family="opus", show=lambda job_id: None) == 0
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "passed"  # re-read under the earlier launch's signature
    assert len(lanes) == 2 and dryrun.standing("opus") == "live"  # it counts for nothing now: the current launch tries


def test_dispatch_holds_a_model_while_an_earlier_launchs_text_awaits_the_reading(lanes, monkeypatch, capsys):
    att = review_then_edit("sol")
    m = dryrun.read_meta("sol")
    m["attempts"].append({"attempt": 2, "state": "passed", "signature": dryrun.signature("sol"),
                          "prompt_sha256": sha(dryrun.PROMPT), "launch_shape": "MOCK-tried"})  # fmt: skip
    dryrun.write_meta(m)
    assert dryrun.standing("sol") == "review" and not dryrun.passed("sol") and att["attempt"] == 1
    prompts(monkeypatch)
    assert dispatch.main(family="sol") == 0
    assert len(lanes) == 1 and "holding sol: its dry run has not passed" in capsys.readouterr().out


# ------------------------------------------------------------------------- D4: a pass counts only for PROMPT

NOTE = "MOCK: a note ahead of the prompt\n\n"


def test_a_dry_run_collected_under_an_earlier_launch_is_judged_against_the_dry_run_prompt(lanes):
    """verify6 seam[2]: judged against the job's prompt.md while not current, it passed and then counted."""
    write_policy(POLICY)
    job = send("sol")
    write_attempt(paths.JOBS / job / "a1", "sol", GOOD, sent=NOTE + dryrun.PROMPT)
    (paths.JOBS / job / "prompt.md").write_text(NOTE + dryrun.PROMPT)
    write_policy(edited_policy())
    dryrun.collect("sol", lambda job_id: done(job) if job_id == job else None)
    att = dryrun.read_meta("sol")["attempts"][0]
    assert (att["state"], att["problems"]) == ("failed", ["the prompt as sent differs from the dry-run prompt"])
    assert att["prompt_sha256"] == sha(dryrun.PROMPT)
    assert (dryrun.folder() / "sol" / "a1" / "prompt.submitted.md").read_text() == NOTE + dryrun.PROMPT
    write_policy(POLICY)  # the launch it tried comes back
    assert dryrun.standing("sol") == "due" and dryrun.authorizing("sol") is None


MISSING = object()


@pytest.mark.parametrize(
    "prompt_sha256, counts",
    [
        (sha(dryrun.PROMPT), True),
        (sha(NOTE + dryrun.PROMPT), False),  # judged, under the old rule, against another prompt
        (None, False),
        (MISSING, True),  # judged before dry runs named their prompt: only an earlier launch's dry run lacks it
    ],
)
def test_a_passed_dry_run_counts_only_when_it_was_sent_the_dry_run_prompt(prompt_sha256, counts):
    att = {"attempt": 1, "state": "passed", "signature": dryrun.signature("opus"), "launch_shape": "MOCK-tried", **BOUND}
    if prompt_sha256 is not MISSING:
        att["prompt_sha256"] = prompt_sha256
    dryrun.write_meta({"family": "opus", "attempts": [att]})
    assert dryrun.passed("opus") is counts and dryrun.standing("opus") == ("passed" if counts else "due")
    assert (dryrun.authorizing("opus") or {}).get("attempt") == (1 if counts else None)


@pytest.mark.parametrize("prompt, standing", [(NOTE + dryrun.PROMPT, "held"), (dryrun.PROMPT, "due")])
def test_an_earlier_launchs_pass_of_another_prompt_leaves_its_failures_holding(prompt, standing):
    earlier = [{"attempt": k, "state": "failed", "signature": "MOCK-earlier"} for k in (1, 2)]
    earlier.append({"attempt": 3, "state": "passed", "signature": "MOCK-earlier", "prompt_sha256": sha(prompt),
                    "launch_shape": "MOCK-tried", **BOUND})  # fmt: skip
    dryrun.write_meta({"family": "opus", "attempts": earlier})
    assert dryrun.standing("opus") == standing


@pytest.mark.parametrize("prompt", [dryrun.PROMPT, NOTE + dryrun.PROMPT, None])
def test_a_drift_hold_outlasts_a_change_of_the_dry_run_prompt(prompt, monkeypatch):
    """Two passed dry runs that later launches left behind hold the model whatever prompt they were judged against.
    A change of the dry-run prompt changes the signature, so the two become an earlier launch's; the hold stands
    until a person sends the next dry run with `--again`."""
    monkeypatch.setattr(dryrun, "drifted", lambda fam, a: 1 if a.get("state") == "passed" else 0)
    earlier = [{"attempt": k, "state": "passed", "signature": "MOCK-earlier", "launch_shape": "MOCK-tried"} for k in (1, 2)]
    for a in earlier:
        if prompt is not None:
            a["prompt_sha256"] = sha(prompt)
    dryrun.write_meta({"family": "opus", "attempts": earlier})
    assert dryrun.standing("opus") == "held" and len(dryrun.held_over("opus")) == 1
    again = {"attempt": 3, "state": "submitted", "signature": dryrun.signature("opus"), "again": True}
    dryrun.write_meta({"family": "opus", "attempts": [*earlier, again]})
    assert dryrun.held_over("opus") == [] and dryrun.standing("opus") == "live"


def test_a_pass_of_another_prompt_left_behind_counts_toward_the_hold_of_its_own_launch(monkeypatch):
    """Within the current launch, a passed dry run judged against another prompt passes nothing, and once a later
    launch leaves it behind it counts toward the drift hold like any other."""
    monkeypatch.setattr(dryrun, "drifted", lambda fam, a: 1 if a.get("state") == "passed" else 0)
    sig = dryrun.signature("opus")
    atts = [{"attempt": 1, "state": "passed", "signature": sig, "launch_shape": "MOCK-tried", "prompt_sha256": sha(p)}
            for p in (dryrun.PROMPT,)]
    atts.append({"attempt": 2, "state": "passed", "signature": sig, "launch_shape": "MOCK-tried",
                 "prompt_sha256": sha(NOTE + dryrun.PROMPT)})  # fmt: skip
    dryrun.write_meta({"family": "opus", "attempts": atts})
    assert dryrun.standing("opus") == "held"


# ------------------------------------------- `--again` restarts the counts and is the hold's last try (hold-spec.md)


def _hold(monkeypatch, atts):
    """MOCK: a passed dry run with `behind` set is one a later launch left behind; each is bound unless it says not."""
    monkeypatch.setattr(dryrun, "drifted", lambda fam, a: 1 if a.get("state") == "passed" and a.get("behind") else 0)
    dryrun.write_meta({"family": "opus", "attempts": [{**BOUND, **a, "attempt": k} for k, a in enumerate(atts, 1)]})
    return dryrun.standing("opus")


def test_after_again_one_drift_makes_the_model_due_and_a_second_holds_it(monkeypatch):
    sig = dryrun.signature("opus")
    fails = [{"state": "failed", "signature": sig}] * 2
    assert _hold(monkeypatch, fails) == "held"
    assert _hold(monkeypatch, [*fails, {"state": "passed", "signature": sig, "again": True}]) == "passed"
    left = {"state": "passed", "signature": sig, "behind": True}
    assert _hold(monkeypatch, [*fails, dict(left, again=True)]) == "due"  # the tick sends a new one
    assert _hold(monkeypatch, [*fails, dict(left, again=True), left]) == "held"


def test_a_return_to_the_launch_that_held_never_brings_back_a_hold_again_ended(monkeypatch):
    sig = dryrun.signature("opus")
    fails = [{"state": "failed", "signature": sig}] * 2
    assert _hold(monkeypatch, [*fails, {"state": "passed", "signature": "MOCK-Y", "again": True}]) == "due"
    assert _hold(monkeypatch, [*fails, {"state": "failed", "signature": "MOCK-Y"}]) == "held"  # no person: still held


def test_the_again_dry_run_is_the_last_try_under_any_launch(monkeypatch):
    sig = dryrun.signature("opus")
    fails = [{"state": "failed", "signature": "MOCK-X"}] * 2
    assert _hold(monkeypatch, [*fails, {"state": "failed", "signature": sig, "again": True}]) == "held"
    assert _hold(monkeypatch, [*fails, {"state": "failed", "signature": "MOCK-Y", "again": True}]) == "held"
    cont = {"state": "failed", "contaminated": True, "signature": sig, "again": True}
    assert _hold(monkeypatch, [*fails, cont]) == "held"


def test_a_failed_last_try_holds_over_an_older_pass_of_its_launch(monkeypatch):
    sig = dryrun.signature("opus")
    atts = [{"state": "passed", "signature": sig}, *[{"state": "failed", "signature": "MOCK-X"}] * 2]
    assert _hold(monkeypatch, atts) == "held"  # the earlier launch holds
    assert _hold(monkeypatch, [*atts, {"state": "failed", "signature": sig, "again": True}]) == "held"
    assert _hold(monkeypatch, [*atts, {"state": "lost", "signature": sig, "again": True}]) == "passed"
    failed = {"state": "failed", "signature": sig, "again": True}  # a person sends a second last try after the first failed
    assert _hold(monkeypatch, [*atts, failed, {"state": "lost", "signature": sig, "again": True}]) == "passed"
    assert _hold(monkeypatch, [*atts[1:], failed, {"state": "lost", "signature": sig, "again": True}]) == "due"


def test_a_dry_run_still_out_when_again_went_counts_when_its_result_comes(monkeypatch):
    sig = dryrun.signature("opus")
    atts = [{"state": "submitted", "signature": "MOCK-Y"}, *[{"state": "failed", "signature": "MOCK-X"}] * 2,
            {"state": "passed", "signature": sig, "again": True, "open": [1]}]  # fmt: skip
    assert _hold(monkeypatch, atts) == "passed"
    atts[0] = {"state": "failed", "contaminated": True, "signature": "MOCK-Y"}
    assert _hold(monkeypatch, atts) == "held"
    del atts[3]["open"]  # a dry run that was not out when the person sent `--again` counts for nothing
    assert _hold(monkeypatch, atts) == "passed"


def test_an_again_dry_run_with_no_answer_goes_again(monkeypatch):
    sig = dryrun.signature("opus")
    fails = [{"state": "failed", "signature": sig}] * 2
    assert _hold(monkeypatch, [*fails, {"state": "lost", "signature": sig, "again": True}]) == "due"
    lost = {"state": "lost", "signature": sig}
    assert _hold(monkeypatch, [*fails, dict(lost, again=True), lost, lost]) == "held"


def test_only_the_latest_again_dry_run_sets_the_counts_and_the_last_try(monkeypatch):
    sig = dryrun.signature("opus")
    fails = [{"state": "failed", "signature": sig}] * 2
    first = {"state": "failed", "signature": "MOCK-X", "again": True}
    assert _hold(monkeypatch, [*fails, first]) == "held"
    assert _hold(monkeypatch, [*fails, first, {"state": "lost", "signature": sig, "again": True}]) == "due"
    assert _hold(monkeypatch, [*fails, first, {"state": "passed", "signature": sig, "again": True}]) == "passed"
    behind = {"state": "passed", "signature": sig, "again": True, "behind": True}
    assert _hold(monkeypatch, [*fails, first, behind]) == "due"


def test_the_model_waits_while_the_again_dry_run_is_out(monkeypatch):
    """The last try's result decides: an older pass clears nothing, and no new dry run goes, until it ends."""
    sig = dryrun.signature("opus")
    atts = [{"state": "passed", "signature": sig}, *[{"state": "failed", "signature": "MOCK-X"}] * 2]
    out = {"state": "submitted", "signature": sig, "again": True}
    assert _hold(monkeypatch, [*atts, out]) == "live" and dryrun.passed("opus") is False
    assert _hold(monkeypatch, [*fails_of("MOCK-X"), dict(out, signature="MOCK-Y")]) == "live"  # not due: no new dry run
    assert _hold(monkeypatch, [*atts, dict(out, state="passed")]) == "passed"
    assert _hold(monkeypatch, [*atts, dict(out, state="failed")]) == "held"
    two = [*fails_of(sig), {"state": "submitted", "signature": "MOCK-Y"}]
    assert _hold(monkeypatch, [*two, dict(out, open=[3])]) == "live"
    two[2] = {"state": "failed", "signature": "MOCK-Y"}  # one failure in the window: the last try still decides
    assert _hold(monkeypatch, [*two, dict(out, open=[3])]) == "live"
    two[2] = dict(two[2], contaminated=True)  # the dry run still out at the `--again` reads as contaminated
    assert _hold(monkeypatch, [*two, dict(out, open=[3])]) == "held"


def fails_of(sig: str) -> list[dict]:
    return [{"state": "failed", "signature": sig}] * 2


def test_the_held_line_names_a_failed_last_try_and_only_counted_drift(monkeypatch, lanes, capsys):
    write_policy(POLICY)
    sig = dryrun.signature("opus")
    _hold(monkeypatch, [*fails_of(sig), {"state": "failed", "signature": sig, "again": True}])
    dryrun.main(family="opus", show=lambda job_id: None)
    out = capsys.readouterr().out
    assert "or that dry run failed" in out and "opus dry run: held" in out and lanes == []
    behind = {"state": "passed", "signature": sig, "behind": True}
    _hold(monkeypatch, [behind, behind, {"state": "lost", "signature": sig, "again": True}])
    dryrun.main(family="opus", show=lambda job_id: None)
    out = capsys.readouterr().out
    assert len(lanes) == 1 and "launched a later context differently" not in out  # due: the last try had no answer
    monkeypatch.setattr(dryrun, "launched_otherwise", lambda fam, a: [f"MOCK-ctx a{a['attempt']}"] if a.get("behind") else [])
    _hold(monkeypatch, [behind, behind, {"state": "failed", "signature": sig, "again": True}])
    dryrun.main(family="opus", show=lambda job_id: None)
    assert "MOCK-ctx" not in capsys.readouterr().out  # held by the last try: the passes before it name nothing
    _hold(monkeypatch, [{"state": "lost", "signature": sig, "again": True}, behind, behind])
    dryrun.main(family="opus", show=lambda job_id: None)
    assert "launched differently from a passed dry run: MOCK-ctx a2, MOCK-ctx a3" in capsys.readouterr().out


def test_again_records_the_dry_runs_still_out(lanes):
    """`send` with `again` lists the attempts still out, and the public record shows both fields."""
    write_policy(POLICY)
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "failed", "signature": "MOCK-X"},
        {"attempt": 2, "state": "submitted", "signature": "MOCK-Y", "job_id": "MOCK-out"},
        {"attempt": 5, "state": "failed", "signature": "MOCK-X"}]})  # fmt: skip  # the next follows the highest
    dryrun.main(family="opus", again=True, show=lambda job_id: None)
    sent = dryrun.read_meta("opus")["attempts"][-1]
    assert len(lanes) == 1 and sent["attempt"] == 6 and sent["again"] is True and sent["open"] == [2]
    dryrun.write_public()
    public = json.loads((paths.OUTPUTS / "dryrun.json").read_text())["opus"]["attempts"][-1]
    assert public["again"] is True and public["open"] == [2]


# ------------------------------------------------------- D5: send and dispatch keep only Subfleet's id for their name

ARABIC = "٢٠٢٦١٢٠٧"  # 20261207 in digits that are not ASCII
BAD_IDS = [
    lambda name: "MOCK-1",
    lambda name: "20261207-120000-MOCK-1",  # Subfleet's form, another name
    lambda name: subfleet_id(f"{name}-a2"),  # another attempt's name
    lambda name: subfleet_id(name.replace("sol", "opus").replace("tcf-", "tcf-x")),
    lambda name: subfleet_id(name) + "\n",
    lambda name: subfleet_id(name) + "x",
    lambda name: "2026120-120000-" + name,
    lambda name: f"{ARABIC}-120000-{name}",
    lambda name: "20261207-120000-" + name + "\u0000",
    lambda name: "20261207-120000-" + name + "\ud800",
    lambda name: "MOCK\u0000x",
    lambda name: 5,
    lambda name: True,
    lambda name: [subfleet_id(name)],
    lambda name: {"id": subfleet_id(name)},
]


def answering(job_id, calls: list):
    """A MOCK `subfleet run` that accepts the run and names its job by `job_id(name)`."""

    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=json.dumps({"job": {"job_id": job_id(cmd[cmd.index("-n") + 1])}}) + "\n", stderr="")

    return run


@pytest.mark.parametrize("job_id", BAD_IDS)
def test_a_dry_run_keeps_no_job_id_but_subfleets_for_the_name_it_sent(monkeypatch, capsys, job_id):
    """verify6 seam[3]: any text id was kept, and one with a NUL or a lone surrogate raised on every later tick."""
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    calls = []
    monkeypatch.setattr(subprocess, "run", answering(job_id, calls))
    assert dryrun.main(family="sol", show=lambda j: pytest.fail("never asked")) == 0
    assert len(calls) == 1 and dryrun.read_meta("sol")["attempts"] == [] and dryrun.standing("sol") == "due"
    out = capsys.readouterr().out
    shown = job_id("tcf-dryrun-sol")
    assert "refusing to record the sol dry run" in out and "MOCK" not in out and "20261207" not in out
    assert not isinstance(shown, str) or shown.strip() not in out


def test_a_dry_run_keeps_subfleets_id_for_each_attempts_name(monkeypatch):
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    calls = []
    monkeypatch.setattr(subprocess, "run", answering(subfleet_id, calls))
    dryrun.write_meta({"family": "sol", "attempts": [{"attempt": 1, "state": "failed", "signature": dryrun.signature("sol")}]})
    assert dryrun.main(family="sol", show=lambda j: None) == 0
    assert dryrun.read_meta("sol")["attempts"][1]["job_id"] == subfleet_id("tcf-dryrun-sol-a2") == "20261207-120000-tcf-dryrun-sol-a2"


@pytest.mark.parametrize("job_id", BAD_IDS)
def test_dispatch_keeps_no_job_id_but_subfleets_for_the_name_it_sent(lanes, monkeypatch, capsys, job_id):
    """verify6 seam[8]: dispatch kept any id in Subfleet's form, whatever name it carried, and the tables publish it."""
    pass_dry_run("sol", "2026-11-20T10:00:00Z")
    past_pilot("sol")
    prompts(monkeypatch)
    calls = []
    monkeypatch.setattr(subprocess, "run", answering(job_id, calls))
    capsys.readouterr()
    assert dispatch.main(family="sol") == 0
    out = capsys.readouterr().out
    assert len(calls) == 1  # a refusal: nothing more goes for that model this tick
    assert not [a for r in store.design_rows() for a in store.read_meta(r["context"])["attempts"] if "job_id" in a]
    name = calls[0][calls[0].index("-n") + 1]
    shown = job_id(name)
    assert "refusing to record" in out and "20261207" not in out and (not isinstance(shown, str) or shown.strip() not in out)
    monkeypatch.setattr(subprocess, "run", answering(subfleet_id, calls))
    assert dispatch.main(family="sol", limit=1) == 0
    kept = [(r["name"], a["job_id"]) for r in store.design_rows() for a in store.read_meta(r["context"])["attempts"] if "job_id" in a]
    assert kept == [(name, subfleet_id(name))]


def test_dispatch_binds_the_id_to_the_name_of_the_attempt_it_sends(lanes, monkeypatch, capsys):
    """A later attempt goes under `<name>-a<n>`, so the id Subfleet gives the first attempt's name is not its id."""
    pass_dry_run("sol", "2026-11-20T10:00:00Z")
    prompts(monkeypatch)
    rows = store.design_rows()
    row = next(r for r in dispatch.eligible(rows, {r["context"]: store.read_meta(r["context"]) for r in rows}) if r["family"] == "sol")
    store.write_meta({"context": row["context"], "attempts": [{"attempt": 1, "state": "failed"}]})
    calls = []
    monkeypatch.setattr(subprocess, "run", answering(lambda name: subfleet_id(row["name"]), calls))
    assert dispatch.main(family="sol") == 0
    assert calls[0][calls[0].index("-n") + 1] == f"{row['name']}-a2" and len(store.read_meta(row["context"])["attempts"]) == 1
    monkeypatch.setattr(subprocess, "run", answering(subfleet_id, calls))
    assert dispatch.main(family="sol") == 0
    assert store.read_meta(row["context"])["attempts"][-1]["job_id"] == subfleet_id(f"{row['name']}-a2")


@pytest.mark.parametrize("name", ["tcf dry", "tcf/../x", "t" * 81])
def test_a_kept_id_reads_as_subfleets_form_whatever_name_it_was_sent_under(name):
    """Both rules bind: the id must be Subfleet's for the name sent and fullmatch `collect.JOB_ID`, so a name outside
    Subfleet's form never yields a kept id."""
    assert dispatch.kept_job_id(f"20261207-120000-{name}", name) is None
    assert dispatch.kept_job_id(subfleet_id("tcf-0001"), "tcf-0001") == "20261207-120000-tcf-0001"


# ---------------------------------------------------------------- D6: a `subfleet run` that raises is a refusal

ERRORS = [
    subprocess.TimeoutExpired(["subfleet", "run"], 120),
    UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    FileNotFoundError(2, "No such file or directory"),
    PermissionError(13, "Permission denied"),
    OSError(5, "Input/output error"),
]


def raising(error, calls: list):
    def run(cmd, **kwargs):
        calls.append(cmd)
        raise error

    return run


@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
def test_a_dry_run_whose_run_raises_counts_as_a_refusal_and_the_tick_goes_on(monkeypatch, capsys, error):
    """verify6 seam[10]: a timeout, output that is not UTF-8 or a command that would not start raised out of the tick."""
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: [])
    calls = []
    monkeypatch.setattr(subprocess, "run", raising(error, calls))
    assert dryrun.main(show=lambda job_id: None) == 0
    assert len(calls) == len(design.FAMILIES)
    assert all(dryrun.read_meta(f)["attempts"] == [] and dryrun.standing(f) == "due" for f in design.FAMILIES)
    out = capsys.readouterr().out
    assert out.count("subfleet did not answer the ") == len(design.FAMILIES) and "denied" not in out and "such file" not in out


@pytest.mark.parametrize("error", ERRORS, ids=lambda e: type(e).__name__)
def test_a_context_whose_run_raises_counts_as_a_refusal_and_the_other_model_goes_on(lanes, monkeypatch, capsys, error):
    for fam in design.FAMILIES:
        pass_dry_run(fam, "2026-11-20T10:00:00Z")
        past_pilot(fam)
    prompts(monkeypatch)
    calls = []
    sol = raising(error, calls)
    opus = answering(subfleet_id, calls)
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (sol if design.PIN["sol"] in cmd else opus)(cmd, **kw))
    capsys.readouterr()
    assert dispatch.main() == 0
    sent = [c for c in calls if design.PIN["sol"] in c]
    assert len(sent) == 1 and len(calls) == 1 + dispatch.MAX_IN_FLIGHT  # sol stops for the tick; opus fills its room
    recorded = [r["family"] for r in store.design_rows() for a in store.read_meta(r["context"])["attempts"] if "job_id" in a]
    assert recorded == ["opus"] * dispatch.MAX_IN_FLIGHT
    out = capsys.readouterr().out
    assert out.count("subfleet did not answer for ") == 1 and "denied" not in out and "such file" not in out


# ------------------------------------------------------------- D7: a job's prompt.md is read only when not current


def test_a_current_dry_run_never_reads_its_jobs_prompt_file(lanes):
    """verify6 seam[11]: a current dry run failed when its job's prompt.md, which it does not need, was a folder."""
    job = send("sol")
    write_attempt(paths.JOBS / job / "a1", "sol", GOOD)
    (paths.JOBS / job / "prompt.md").mkdir()
    att = gather("sol", job)
    assert att["state"] == "passed", att["problems"]
    assert not (dryrun.folder() / "sol" / "a1" / "prompt.submitted.md").exists()


def test_an_earlier_launchs_dry_run_keeps_a_copy_of_its_jobs_prompt_file(lanes):
    write_policy(POLICY)
    job = send("opus")
    write_attempt(paths.JOBS / job / "a1", "opus", GOOD)
    (paths.JOBS / job / "prompt.md").write_text(dryrun.PROMPT)
    write_policy(edited_policy())
    dryrun.collect("opus", lambda job_id: done(job) if job_id == job else None)
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "passed"
    assert (dryrun.folder() / "opus" / "a1" / "prompt.submitted.md").read_text() == dryrun.PROMPT


# ------------------------------------------------------ D8, D9: final.md and the stream, read as collect reads them


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_lone_surrogate_in_the_final_message_is_written_out_as_collect_writes_it(family):
    """verify6 rules[6]: judge wrote final.md with no error handler and raised UnicodeEncodeError."""
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, GOOD + "\n\ud800")
    rec = dryrun.judge(family, folder)
    assert rec["state"] == "passed", rec["problems"]
    assert (folder / "final.md").read_text() == GOOD + "\n\\ud800"


COMMAND = {
    "sol": {"type": "item.completed", "item": {"type": "command_execution", "command": "cat MOCK-note"}},
    "opus": {"type": "assistant", "message": {"model": audit.CLAUDE_MODEL, "content": [{"type": "tool_use", "name": "Read", "input": {}}]}},
}
OTHER = {"sol": {"type": "item.completed", "item": {"type": "reasoning", "text": "MOCK"}}, "opus": {"type": "system", "subtype": "MOCK"}}


@pytest.mark.parametrize("family", design.FAMILIES)
@pytest.mark.parametrize("joint", [b"\r", b"\r\n", b"\x0b", b"\x1c", "\x85".encode(), "\u2028".encode()])
def test_collect_and_the_dry_run_give_the_audit_the_same_stream(monkeypatch, family, joint):
    """verify6 seam[4]: the dry run read the stream with universal newlines, so a lone CR split a line that collect
    read whole, and the two audits disagreed on the same bytes. Whatever the audit makes of such a line, the two
    modules give it the same text and so reach the same verdict."""
    folder = paths.PRIVATE / "MOCK-joint" / family
    write_attempt(folder, family, GOOD)
    lines = (folder / "stream.jsonl").read_bytes().split(b"\n")
    lines.insert(2, json.dumps(COMMAND[family]).encode() + joint + json.dumps(OTHER[family]).encode())
    raw = b"\n".join(lines)
    (folder / "stream.jsonl").write_bytes(raw)
    other = folder.parent / f"{family}-collect"
    shutil.copytree(folder, other)
    seen = []
    name = "claude" if family == "opus" else "codex"
    real = getattr(audit, name)

    def spy(stream, *args):
        out = real(stream, *args)
        seen.append((stream, out))
        return out

    monkeypatch.setattr(audit, name, spy)
    dry = dryrun.judge(family, folder)
    row = {"family": family, "prompt": "MOCK", "arm": "grid", "cell": "all"}
    ctx = collect.judge(row, other, prompt_sha256=sha(dryrun.PROMPT))
    (dry_stream, dry_check), (ctx_stream, ctx_check) = seen
    assert dry_stream == ctx_stream == raw.decode("utf-8", errors="replace")
    assert dry_check == ctx_check and dry["tool_calls"] == ctx["tool_calls"]


@pytest.mark.parametrize("family", design.FAMILIES)
def test_a_stream_that_is_not_utf8_fails_the_dry_run_as_it_fails_a_context(family):
    folder = paths.PRIVATE / "MOCK" / family
    write_attempt(folder, family, GOOD)
    with (folder / "stream.jsonl").open("ab") as f:
        f.write(b'{"type": "MOCK \xff"}\n')
    rec = dryrun.judge(family, folder)
    assert rec["state"] == "failed" and collect.NOT_UTF8 in rec["problems"]


# ---------------------------------------------------------- D10: a replicate record that does not read holds wave 3

WAVE_3_HELD = "holding wave 3: design/replicates.json does not record a number of contexts a share from 3 to 6"


@pytest.mark.parametrize(
    "body",
    ['{"replicates": null}', "{}", "[]", "4", "null", "MOCK not JSON", '{"replicates": "5"}', '{"replicates": 7}',
     '{"replicates": 2}', '{"replicates": true}', '{"replicates": 4.0}', '{"replicates": 4.5}', b"\xff\xfe",
     "[" * 100_000 + "]" * 100_000, None],  # fmt: skip
)
def test_a_replicate_record_that_does_not_read_lets_no_wave_3_context_go_and_raises_nothing(monkeypatch, capsys, tmp_path, body):
    """verify6 analysis[6], dispatch's half: a malformed record raised out of dispatch, or let a text or a fraction count."""
    rows = store.design_rows()
    monkeypatch.setattr(paths, "DESIGN", tmp_path)
    record = tmp_path / "replicates.json"
    if body is None:
        record.mkdir()  # a folder where the record should be
    else:
        record.write_bytes(body if isinstance(body, bytes) else body.encode())
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_HELD + "\n"
    metas = {r["context"]: {"attempts": [{"attempt": 1, "state": "passed"}] if r["wave"] == 1 else []} for r in rows}
    todo = dispatch.eligible(rows, metas)
    assert todo and max(r["replicate"] for r in todo) == design.R_BASE and {r["wave"] for r in todo} == {2}


@pytest.mark.parametrize("n", range(design.R_BASE, design.R_MAX + 1))
def test_a_replicate_record_that_reads_sets_how_far_wave_3_goes(monkeypatch, capsys, tmp_path, n):
    from cutoff import analysis

    rows = store.design_rows()
    monkeypatch.setattr(paths, "DESIGN", tmp_path)
    # Wave 1's rows pass the rule's own checks, and the rule on them gives n (fix run 8, D2: a record counts
    # only while it agrees with the rule; tests/test_r8_analysis.py checks that on MOCK tables).
    monkeypatch.setattr(analysis, "wave_1_gate", lambda: ([], [], None))
    monkeypatch.setattr(analysis, "rule_now", lambda answers: (n, None, None))
    (tmp_path / "replicates.json").write_text(json.dumps({"replicates": n, "MOCK": "other fields stay"}))
    assert dispatch.replicates_allowed() == n and capsys.readouterr().out == ""
    metas = {r["context"]: {"attempts": [{"attempt": 1, "state": "passed"}] if r["wave"] == 1 else []} for r in rows}
    assert max(r["replicate"] for r in dispatch.eligible(rows, metas)) == n

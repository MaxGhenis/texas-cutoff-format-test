"""The blinded reading of `prior_context` texts: each text is read under its own rubric, a study
context's or a dry run's, and a decision filed under one never clears a text read under the other. The
public record holds fixed reason codes, and the reader's own words stay private. A text no file can hold
fails its answer instead of stopping collection. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import csv
import hashlib
import json
import re

import pytest
from test_bookkeeping import GRID, attempt_folder, registered_prompt  # noqa: F401  (a fixture)
from test_dryrun import write_attempt
from test_response import answer, fenced

from cutoff import audit, cli, collect, design, dryrun, paths, public, store

READER = f"{audit.CLAUDE_MODEL}, Subfleet job 20261207-120000-tcf-reader"
# A dry run's text that bears on the study but not on the dry run's rubric (arithmetic or a word to write).
TEXT = "MOCK: the provider's system prompt says the Republican keeps the governorship."


def dry_run_in_review(text: str, family: str = "opus") -> dict:
    """A current dry run whose `prior_context` awaits the reading."""
    folder = dryrun.folder() / family / "a1"
    write_attempt(folder, family, f"```json\n{json.dumps({'product': 391, 'prior_context': text})}\n```")
    rec = dryrun.judge(family, folder)
    att = {"attempt": 1, "job_id": "MOCK-dry", "signature": dryrun.signature(family), **rec}
    dryrun.write_meta({"family": family, "attempts": [att]})
    return att


def study_in_review(text: str) -> dict:
    """A study context whose `prior_context` awaits the reading."""
    rec = collect.judge(GRID, attempt_folder(fenced(answer(prior=text))))
    att = {"attempt": 1, "job_id": "MOCK", **rec}
    store.write_meta({"context": GRID["context"], "attempts": [att]})
    return att


def public_rows() -> list[dict]:
    with collect.PRIOR_REVIEW.open() as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------------------------- the rubric


def test_a_dry_run_reading_never_clears_a_study_answer_with_the_same_text(registered_prompt):
    dry = dry_run_in_review(TEXT)
    assert dry["state"] == "review" and collect.rubric_of(dry["prior_key"]) == "dryrun"
    assert collect.decide(dry["prior_key"][:12], "clean", "MOCK: nothing about arithmetic", READER, code="unrelated") == 0
    assert dryrun.reread(dry) and dry["state"] == "passed"
    study = collect.judge(GRID, attempt_folder(fenced(answer(prior=TEXT))))
    assert study["state"] == "review" and study["prior_key"] != dry["prior_key"]
    store.write_meta({"context": GRID["context"], "attempts": [{"attempt": 1, "job_id": "MOCK", **study}]})
    assert not collect.rejudge(GRID, store.read_meta(GRID["context"]), study) and study["state"] == "review"
    assert collect.flagged()[study["prior_key"]] == {"text": TEXT, "rubric": "study", "count": 1, "decision": ""}
    # The study text gets its own reading, and its decision leaves the dry run's alone.
    assert collect.decide(study["prior_key"][:12], "contaminated", "MOCK: a forecast of the race", READER, code="topic") == 0
    assert collect.rejudge(GRID, store.read_meta(GRID["context"]), study) and study["state"] == "failed"
    assert collect.prior_decisions("study") == {study["prior_key"]: "contaminated"}
    assert collect.prior_decisions("dryrun") == {dry["prior_key"]: "clean"}


@pytest.mark.parametrize("rubric", audit.RUBRICS)
def test_the_key_names_its_rubric_and_equal_texts_share_it_within_one(rubric):
    other = next(r for r in audit.RUBRICS if r != rubric)
    key = audit.prior_key(" MOCK text ", rubric)
    assert key == audit.prior_key("MOCK text", rubric) != audit.prior_key("MOCK text", other)
    assert re.fullmatch(rf"{rubric}-[0-9a-f]{{64}}", key) and collect.rubric_of(key) == rubric
    with pytest.raises(ValueError):
        audit.prior_key("MOCK text", "MOCK-rubric")


def test_flags_shows_each_texts_rubric_and_nothing_of_its_context(registered_prompt, capsys):
    dry = dry_run_in_review(TEXT)
    study = study_in_review(TEXT)
    assert cli.main(["flags"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(collect.READING_RULE)
    study_at, dry_at = out.index(collect.RUBRIC_HEADINGS["study"]), out.index(collect.RUBRIC_HEADINGS["dryrun"])
    assert study_at < out.index(collect.short_key(study["prior_key"])) < dry_at < out.index(collect.short_key(dry["prior_key"]))
    assert collect.short_key(study["prior_key"]).startswith("study-") and collect.short_key(dry["prior_key"]).startswith("dryrun-")
    for codes in collect.REASON_CODES.values():
        assert all(code in out for code in codes)
    hidden = [GRID[k] for k in ("context", "file", "cell", "prompt", "request_id", "name")]
    hidden += [*design.FAMILIES, *design.PIN.values(), *design.MODEL.values(), "grid", "alone", "told", "0.4"]
    for word in hidden:
        assert not re.search(rf"(?<![\w.-]){re.escape(str(word))}(?![\w.-])", out), word


def test_a_decision_filed_before_keys_named_their_rubric_holds_only_for_the_dry_run_that_carries_it():
    """Rows filed before this change keep their bare SHA-256 keys and no rubric. Only dry runs went out before the stamp."""
    legacy = hashlib.sha256(TEXT.encode()).hexdigest()
    collect.PRIOR_REVIEW.parent.mkdir(parents=True, exist_ok=True)
    collect.PRIOR_REVIEW.write_text(f"key,decision,reason,reader,read_at\n{legacy},clean,MOCK reason,MOCK reader,2026-11-20T00:00:00Z\n")
    assert collect.rubric_of(legacy) == "dryrun" and collect.prior_decisions("study") == {}
    assert collect.prior_decisions("dryrun") == collect.prior_decisions() == {legacy: "clean"}
    dry = {"attempt": 1, "state": "review", "prior_key": legacy}
    assert dryrun.reread(dry) and dry["state"] == "passed"
    study = {"attempt": 1, "state": "review", "prior_key": legacy}
    assert not collect.rejudge(GRID, {}, study) and study["state"] == "review"
    # A new filing keeps the old row's key and decision. Its reason and reader, in no form the package writes today,
    # stay in the private store (fix run 8, B1).
    new = dry_run_in_review("MOCK: another text")
    assert collect.decide(new["prior_key"][:12], "clean", "MOCK: nothing about arithmetic", READER, code="unrelated") == 0
    rows = public_rows()
    assert [(r["key"], r["decision"]) for r in rows] == [(legacy, "clean"), (new["prior_key"], "clean")]
    assert rows[0]["reason"] == rows[0]["reader"] == public.OLDER and rows[0]["read_at"] == "2026-11-20T00:00:00Z"
    assert collect.prior_decisions("dryrun") == {legacy: "clean", new["prior_key"]: "clean"}


# ----------------------------------------------------------------------------------------- the public reason


def test_the_public_record_holds_a_reason_code_and_the_readers_words_stay_private(registered_prompt):
    text = "MOCK: I recall the pause."
    att = study_in_review(text)
    prefix = att["prior_key"][:12]
    quote = "recall the pause"  # shorter than the old twenty-character overlap check
    for code, reader in (("", READER), ("MOCK-code", READER), ("folder-note", READER), ("restates-prompt", "MOCK-model"),
                         ("restates-prompt", f"{audit.CLAUDE_MODEL} {quote}"), ("restates-prompt", "/Users/MOCK-lane")):  # fmt: skip
        assert collect.decide(prefix, "clean", quote, reader, code=code) == 1, (code, reader)
    assert collect.decide(prefix, "clean", "  ", READER, code="restates-prompt") == 1
    assert collect.prior_decisions() == {} and not collect.PRIOR_REVIEW.exists()
    assert collect.decide(prefix, "clean", quote, READER, code="restates-prompt") == 0
    assert collect.decide(prefix, "contaminated", "MOCK: changed mind", READER, code="topic") == 1  # a filed decision stands
    rows = public_rows()
    assert rows == [{"key": att["prior_key"], "decision": "clean", "reason": "restates-prompt", "reader": READER,
                     "read_at": rows[0]["read_at"]}]  # fmt: skip
    public = collect.PRIOR_REVIEW.read_text()
    assert quote not in public and "pause" not in public
    with (paths.PRIVATE / "review" / "prior_context_texts.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"key": att["prior_key"], "text": text, "reason": quote}]


def test_flags_files_a_decision_with_its_code(registered_prompt):
    att = study_in_review("MOCK: I recall the pause.")
    base = ["flags", "--clean", att["prior_key"][:12], "--reason", "MOCK: my words", "--reader", READER]
    assert cli.main(base) == 1
    assert cli.main([*base, "--code", "restates-prompt"]) == 0
    assert public_rows()[0]["reason"] == "restates-prompt"


def test_unexpected_launch_and_attestation_fields_stay_out_of_the_public_tables(registered_prompt):
    sentinel = "/MOCK/lane-home/SENTINEL"

    def taint(folder):
        launch = json.loads((folder / "launch.json").read_text())
        argv = launch["argv"]
        argv[argv.index("--model" if "--model" in argv else "-m") + 1] = sentinel
        argv += ["--MOCK-flag", sentinel]
        launch.update(cwd=sentinel, model=sentinel, MOCK_field={"x": sentinel})
        fin = {"attestation": {"status": sentinel, "served_model": sentinel, "model": sentinel},
               "outcome": {"cls": sentinel}, "model": sentinel}  # fmt: skip
        (folder / "launch.json").write_text(json.dumps(launch))
        (folder / "finalization.json").write_text(json.dumps(fin))
        return folder

    rec = collect.judge(GRID, taint(attempt_folder(fenced(answer()))))
    store.write_meta({"context": GRID["context"], "attempts": [{"attempt": 1, "job_id": "MOCK", **rec}]})
    collect.write_tables()
    folder = dryrun.folder() / "sol" / "a1"
    write_attempt(folder, "sol", f"```json\n{json.dumps({'product': 391, 'prior_context': 'none'})}\n```")
    dry = dryrun.judge("sol", taint(folder))
    dryrun.write_meta({"family": "sol", "attempts": [{"attempt": 1, "job_id": "MOCK-dry", "signature": dryrun.signature("sol"), **dry}]})
    dryrun.write_public()
    assert rec["state"] == dry["state"] == "failed"
    for name in ("attempts.csv", "dryrun.json"):
        assert "SENTINEL" not in (paths.OUTPUTS / name).read_text(), name


# ---------------------------------------------------------------------------------------- an unreadable text


def test_an_unreadable_prior_context_fails_its_answer_instead_of_stopping_collection(registered_prompt):
    lone = "MOCK \ud800 text"  # JSON escapes it as \ud800, which parses back to a lone surrogate
    assert "\\ud800" in fenced(answer(prior=lone)) and not audit.readable(lone) and audit.readable(TEXT)
    assert audit.prior_key(lone, "study").startswith("study-")
    rec = collect.judge(GRID, attempt_folder(fenced(answer(prior=lone))))
    assert rec["state"] == "failed" and rec["prior_key"] is None
    assert rec["problems"] == ["answer: prior_context is not valid Unicode"]
    folder = dryrun.folder() / "sol" / "a1"
    write_attempt(folder, "sol", f"```json\n{json.dumps({'product': 391, 'prior_context': lone})}\n```")
    rec = dryrun.judge("sol", folder)
    assert rec["state"] == "failed" and rec["prior_key"] is None and not rec["prior_context_none"]
    assert rec["problems"] == ["answer: prior_context is not valid Unicode"]

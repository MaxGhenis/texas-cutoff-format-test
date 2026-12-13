"""Round 7: the replicate rule's own gate, the attempts table's cut rows, one reading after the stamp, the
Holm chances in the planning table, the missing-list note, an unreadable rule record, a run that raises,
a proof with no receipt, the tables' headers, the design columns as their own reason, and the
attestations that count for nothing. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import builtins
import csv
import io
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from mock import mock_reference, mock_rows
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation, UnknownAttestation
from opentimestamps.core.op import OpSHA1
from opentimestamps.core.serialize import BytesSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile
from scipy import stats
from test_analysis import in_range, public_tables, wave_1_passed, write_public
from test_bookkeeping import mock_stamp, write_manifest
from test_r3_analysis import RUNS_ONCE, interim, run_main, settled, write_attempts

from cutoff import analysis as A
from cutoff import cli, collect, design, paths, power, registration, store
from cutoff.jump import QUESTIONS

REAL_DESIGN = paths.DESIGN  # read at import, before any test points it elsewhere
NO_PROOF = "SHA256SUMS.ots does not read as an OpenTimestamps proof of a SHA-256"
NO_ATTESTATION = "SHA256SUMS.ots holds neither a calendar's receipt at an https address with a host nor a Bitcoin attestation"
NONE_FOUND = "Registration: none found (prereg/registration/SHA256SUMS is missing)"
SENT = "outputs/ lists contexts that went out, and dispatch sends none without the list and its proof"


# ------------------------------------------------------------------------------- E1: the rule's own gate


def wave_1_grid(rows) -> list[str]:
    return sorted({r["context"] for r in rows if r["wave"] == 1 and r["arm"] == "grid"})


def test_the_rule_writes_nothing_while_passed_wave_1_contexts_lack_rows(monkeypatch, capsys):
    """The gate compared the table with the store by context only, so a table missing one share of six
    passed wave-1 grid contexts wrote a record of six where the whole table gives four, for good."""
    rows = in_range(mock_rows(sd=9.0))
    wave_1_passed()
    public_tables(monkeypatch, rows)
    rule = A.rule_now()[0]
    drop = set(wave_1_grid(rows)[::2])
    assert len(drop) == 6
    write_public([r for r in rows if not (r["context"] in drop and r["key"] == "dem_50.5")])
    assert A.rule_now()[0] != rule  # the rule on the cut table would pick another number
    assert A.write_replicates() == 1
    assert capsys.readouterr().out == (
        "outputs/answers.csv does not hold exactly wave 1's passed answers (6 passed attempts lack their answer rows or repeat "
        "one, 0 answer rows come from no passed attempt, 0 answer rows differ from their context's design columns): run "
        "`cutoff collect` first\n"
    )
    assert not (paths.DESIGN / "replicates.json").exists()
    write_public(rows)  # collect writes the table whole: now the rule writes the whole table's number
    assert A.write_replicates() == 0
    assert json.loads((paths.DESIGN / "replicates.json").read_text())["replicates"] == rule


def test_the_rule_writes_nothing_while_a_failed_attempts_rows_stand_beside_the_passed_ones(monkeypatch, capsys):
    """Six wave-1 grid contexts failed once and passed on a second attempt. The failed attempts' answers in
    the table entered the spreads, and the gate let them through."""
    rows = in_range(mock_rows(sd=9.0))
    drop = set(wave_1_grid(rows)[::2])
    for r in store.design_rows():
        if r["wave"] == 1:
            states = ("failed", "passed") if r["context"] in drop else ("passed",)
            store.write_meta({"context": r["context"], "attempts": [{"attempt": i, "state": s} for i, s in enumerate(states, 1)]})
    passed = [{**r, "attempt": 2} if r["context"] in drop else r for r in rows]
    failed = [{**r, "value": r["value"] + 40.0} for r in rows if r["context"] in drop]  # attempt 1, which failed
    public_tables(monkeypatch, passed + failed)
    assert A.write_replicates() == 1
    out = capsys.readouterr().out
    assert f"(0 passed attempts lack their answer rows or repeat one, {len(failed)} answer rows come from no passed attempt, 0 " in out
    assert out.endswith("run `cutoff collect` first\n") and not (paths.DESIGN / "replicates.json").exists()
    write_public(passed)
    assert A.write_replicates() == 0


@pytest.mark.parametrize("where", ["a wave-1 row under another wave", "a wave-2 context's row that says wave 1"])
def test_the_rule_writes_nothing_while_a_row_sits_under_other_design_columns(monkeypatch, capsys, where):
    rows = mock_rows(sd=1.0)
    wave_1_passed()
    if where == "a wave-1 row under another wave":
        victim = next(i for i, r in enumerate(rows) if r["wave"] == 1)
        rows[victim] = {**rows[victim], "wave": 2}
        counts = "0 passed attempts lack their answer rows or repeat one, 0 answer rows come from no passed attempt, 1 answer row"
    else:
        victim = next(i for i, r in enumerate(rows) if r["wave"] == 2)
        rows[victim] = {**rows[victim], "wave": 1}
        counts = "0 passed attempts lack their answer rows or repeat one, 1 answer rows come from no passed attempt, 1 answer row"
    public_tables(monkeypatch, rows)
    assert A.write_replicates() == 1
    assert f"({counts}s differ from their context's design columns)" in capsys.readouterr().out
    assert not (paths.DESIGN / "replicates.json").exists()


@pytest.mark.parametrize("table, edit, words", [
    ("attempts.csv", "row", "outputs/attempts.csv holds 1 row with a missing or extra column"),
    ("attempts.csv", "header", "the header of outputs/attempts.csv differs from its registered columns"),
    ("answers.csv", "header", "the header of outputs/answers.csv differs from its registered columns"),
])  # fmt: skip
def test_the_rule_needs_both_tables_whole_under_their_registered_headers(monkeypatch, capsys, table, edit, words):
    rows = mock_rows(sd=1.0)
    wave_1_passed()
    public_tables(monkeypatch, rows)
    write_public(rows)
    path = paths.OUTPUTS / table
    text = path.read_text()
    path.write_text(text.rstrip("\n") + ",MOCK-extra\n" if edit == "row" else text.replace(",job_id", ",MOCK_job", 1))
    assert A.write_replicates() == 1
    assert capsys.readouterr().out == f"{words}: run `cutoff collect` first\n"
    assert not (paths.DESIGN / "replicates.json").exists()


# --------------------------------------------------------------------- E2: the attempts table's cut rows


def test_a_cut_row_of_a_failed_attempt_whose_context_passed_later_keeps_the_run_interim(monkeypatch):
    """A cut attempt row that opens no context: only the attempts table's cut count keeps the run interim."""
    rows = mock_rows(sd=1.0)
    victim = "opus-1.sol.alone.dem_53.0.r1"
    settled(monkeypatch, [{**r, "attempt": 2} if r["context"] == victim else r for r in rows])
    write_attempts({victim: ("failed", "passed")})
    out, text = run_main()
    assert out["complete"] is True
    path = paths.OUTPUTS / "attempts.csv"
    lines = path.read_text().splitlines(keepends=True)
    i = next(k for k, line in enumerate(lines) if line.startswith(victim + ",1,"))
    lines[i] = lines[i].rstrip("\n") + ",MOCK-extra\n"
    path.write_text("".join(lines))
    out, text = run_main()
    # A cut row could be one of wave 1's, so the record stands unchecked (analysis-c); the cut row is the one reason.
    assert out["design"]["open"] == 0 and out["replicate_rule"]["agree"] is None and out["rows_off_design"] == 0
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
    assert out["rows_with_wrong_columns"] == {"answers": 0, "attempts": 1} and out["complete"] is False
    assert interim(text) == ("**INTERIM.** The answer and attempt tables hold cut rows (0 answer rows and 1 attempt row with a "
                             f"missing or extra column). {RUNS_ONCE}")  # fmt: skip


# ------------------------------------------------------------------------ E3: one reading after the stamp


def stamped(monkeypatch, root, rows) -> None:
    """A MOCK repository at `root` with design/ registered and stamped, and settled public tables."""
    monkeypatch.setattr(paths, "ROOT", root)
    folder = root / "design"
    folder.mkdir()
    shutil.copyfile(REAL_DESIGN / "contexts.csv", folder / "contexts.csv")
    (folder / "reference.json").write_text(json.dumps(mock_reference()))
    monkeypatch.setattr(paths, "DESIGN", folder)
    monkeypatch.setattr(registration, "SCOPE", ("design/",))
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    write_public(rows)
    names = registration.scope()
    assert names == ["design/contexts.csv", "design/reference.json"]
    write_manifest(names)
    mock_stamp()
    (folder / "replicates.json").write_text(json.dumps({"replicates": 3, "decided_at": "MOCK-time"}))


def test_after_the_stamp_main_opens_each_file_once(monkeypatch, isolated_store):
    """The registration check hashed design/contexts.csv and design/reference.json a second time, after the
    analysis had read them, so the report could describe other bytes than the numbers came from."""
    stamped(monkeypatch, isolated_store, mock_rows(sd=1.0))
    opened: Counter = Counter()
    real = builtins.open

    def counting(file, mode="r", *args, **kwargs):
        if "r" in mode and isinstance(file, (str, Path)):
            opened[Path(file).name] += 1
        return real(file, mode, *args, **kwargs)

    real_os_open = os.open

    def counting_os(file, flags, *args, **kwargs):
        if not flags & (os.O_WRONLY | os.O_RDWR):
            opened[Path(file).name] += 1
        return real_os_open(file, flags, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(builtins, "open", counting)
        m.setattr(io, "open", counting)  # pathlib opens through io.open
        m.setattr(os, "open", counting_os)  # `analysis.load_record` opens the record without waiting on a FIFO
        out, text = run_main()
    assert out["complete"] is True and "Every registered file matches the list, and the list covers every registered file." in text
    names = ("answers.csv", "attempts.csv", "replicates.json", "contexts.csv", "reference.json")
    assert {name: opened[name] for name in names} == dict.fromkeys(names, 1)


def test_the_registration_report_describes_the_bytes_the_numbers_came_from(monkeypatch, isolated_store):
    """The analysis read a reference.json whose sealed jumps sat 10 points off, and the registered file came
    back before the check hashed it: the report said every registered file matched the list."""
    stamped(monkeypatch, isolated_store, mock_rows(sd=1.0))
    reference = paths.DESIGN / "reference.json"
    registered = reference.read_text()
    reference.write_text(json.dumps(mock_reference(offset=10.0)))
    real = A.read_tables

    def read_then_restore():
        out = real()
        reference.write_text(registered)
        return out

    monkeypatch.setattr(A, "read_tables", read_then_restore)
    out, text = run_main()
    assert not out["bridge"]["opus"]["ercot_pause_lifted"]["holds"]  # the numbers came from the shifted file
    reg = json.loads((paths.OUTPUTS / "results.json").read_text())["registration"]
    assert reg["changed"] == [{"file": "design/reference.json", "state": "changed", "deviations": []}]
    assert "- `design/reference.json` (changed): NO DEVIATION RECORD NAMES IT" in text
    assert "Every registered file matches the list" not in text
    # A deviation record names a change by the hash of the bytes the run read, not of the file put back.
    mark = A.hashlib.sha256(json.dumps(mock_reference(offset=10.0)).encode()).hexdigest()[:12]
    (registration.REGISTRATION.parent / "2026-12-08-MOCK.md").write_text(f"MOCK: design/reference.json (now {mark}) because ...")
    reference.write_text(json.dumps(mock_reference(offset=10.0)))
    out, text = run_main()
    reg = json.loads((paths.OUTPUTS / "results.json").read_text())["registration"]
    assert reg["changed"] == [{"file": "design/reference.json", "state": "changed", "deviations": ["prereg/2026-12-08-MOCK.md"]}]
    # With the registered file read, the same run reports no change.
    monkeypatch.setattr(A, "read_tables", real)
    out, text = run_main()
    assert out["complete"] is True and "Every registered file matches the list" in text


def test_a_design_table_read_from_bytes_matches_the_stores_reading():
    assert A.design_table((REAL_DESIGN / "contexts.csv").read_bytes()) == store.design_rows()


# ----------------------------------------------------------------------- E4: Holm in the planning table


def test_the_holm_chances_follow_from_the_planning_tables_own_approximation():
    """README gave 72% and 59%, which an exact-t simulation gives, while power.py's approximation gives
    80% for one test. The table now computes the Holm chances under that same approximation."""
    se, margin = design.required_se("ercot_pause_lifted"), design.MARGIN["ercot_pause_lifted"]
    each, both = power.holm_equivalence_power(se, margin)
    one, half = power.equivalence_power(se, margin), power.equivalence_power(se, margin, alpha=0.025)
    assert (round(one, 3), round(half, 3), round(each, 3), round(both, 3)) == (0.800, 0.634, 0.739, 0.612)
    # The same chances, by drawing the two differences and running analysis.holm on the approximate p-values.
    rng = np.random.default_rng(20261208)
    draws = rng.normal(0.0, se, size=(200_000, 2))
    ps = stats.t.sf((margin - np.abs(draws)) / se, design.N_FILES - 1)
    adjusted = np.array([A.holm(list(p)) for p in ps[:20_000]])
    ok = adjusted < A.ALPHA
    assert abs(ok[:, 0].mean() - each) < 0.01 and abs(ok.all(axis=1).mean() - both) < 0.01
    first, second = ps[:, 0], ps[:, 1]
    each_exact = ((first < 0.025) | ((first < 0.05) & (second < 0.025))).mean()
    both_exact = ((np.minimum(first, second) < 0.025) & (np.maximum(first, second) < 0.05)).mean()
    assert abs(each_exact - each) < 0.004 and abs(both_exact - both) < 0.004


def test_the_planning_table_prints_the_holm_chances_and_matches_the_committed_file():
    text = power.table()
    assert ("At that error, under the same approximation and with the two primary differences varying independently, "
            "Holm's adjustment leaves each primary a 74% chance of a verdict of equivalent and both a 61% chance.") in text  # fmt: skip
    assert (paths.ROOT / "outputs" / "power.md").read_text() == text


# ------------------------------------------------------------------------------ E5: the missing-list note


def write_rows(name: str, columns: list[str], rows: list[dict], tail: str = "") -> None:
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (paths.OUTPUTS / name).open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        fh.write(tail)


@pytest.mark.parametrize("state", ["answer rows only", "attempt rows only", "a cut row only"])
def test_each_sign_of_a_context_sent_alone_brings_the_missing_list_note(monkeypatch, state):
    rows = mock_rows(sd=1.0)
    public_tables(monkeypatch, [])
    answers = rows[:3] if state == "answer rows only" else []
    attempts = [{"context": rows[0]["context"], "attempt": 1, "state": "passed"}] if state == "attempt rows only" else []
    write_rows("answers.csv", collect.ANSWER_COLUMNS, answers, tail="opus-1.sol.alone.dem_53.0.r1,opus-1\n" if state == "a cut row only" else "")
    write_rows("attempts.csv", collect.ATTEMPT_COLUMNS, attempts)
    tables = A.read_tables()
    terms = (bool(tables["answers"]), bool(tables["attempts"]), any(tables["wrong_columns"].values()))
    assert terms == {"answer rows only": (True, False, False), "attempt rows only": (False, True, False),
                     "a cut row only": (False, False, True)}[state]  # fmt: skip
    out, text = run_main()
    reg = json.loads((paths.OUTPUTS / "results.json").read_text())["registration"]
    assert reg == {"registered": False, "stamped": False, "stamp_problems": [SENT], "changed": []}
    assert f"{NONE_FOUND}, though {SENT}." in text and out["complete"] is False


# ------------------------------------------------------------------- E6: an unreadable record, a raising run

UNREADABLE = {
    "null": b'{"replicates": null}', "no key": b"{}", "a list": b"[]", "a bare number": b"3", "not JSON": b"not json",
    "a float": b'{"replicates": 3.0}', "a string": b'{"replicates": "3"}', "two": b'{"replicates": 2}',
    "seven": b'{"replicates": 7}', "true": b'{"replicates": true}', "bytes that are not text": b"\xff\xfe\x00",
    "nested past the parser": b"[" * 100_000,
}  # fmt: skip
UNREAD_WORDS = "design/replicates.json does not read as the replicate rule's record, so the record counts as missing"


@pytest.mark.parametrize("body", UNREADABLE)
def test_a_record_that_does_not_read_counts_as_missing_and_never_raises(monkeypatch, capsys, body):
    """A record of null, {}, [], a bare number or non-JSON made analyze and the rule raise. A float or
    `true` read as three, so a hand edit to 3.0 gave a final run."""
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    (paths.DESIGN / "replicates.json").write_bytes(UNREADABLE[body])
    out, text = run_main()
    assert out["record_file"] == "unreadable" and out["complete"] is False
    assert out["replicate_rule"]["recorded"] is None and out["replicate_rule"]["used"] == design.R_BASE
    assert interim(text) == f"**INTERIM.** {UNREAD_WORDS.capitalize()}. {RUNS_ONCE}"
    rule = out["replicate_rule"]["rule_now"]
    assert f"**design/replicates.json does not read as the replicate rule's record; on wave 1's answers the rule gives {rule}.**" in text
    capsys.readouterr()
    assert A.write_replicates() == 1  # the rule writes once, and never over a file that stands
    assert capsys.readouterr().out == "design/replicates.json exists already: it does not read as the rule's record\n"
    assert (paths.DESIGN / "replicates.json").read_bytes() == UNREADABLE[body]


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_a_whole_number_from_3_to_6_reads(n):
    assert A.read_record(json.dumps({"replicates": n}).encode()) == ({"replicates": n}, "reads")
    assert A.read_record(None) == (None, "missing")


UNREAD_MD = ("# The three arms on Texas: results\n\n**INTERIM.** The last run of `cutoff analyze` could not read its inputs and "
             "stopped before it wrote any result; nothing here is a registered result.\n")  # fmt: skip


@pytest.mark.parametrize("failure", ["reference.json does not read", "an answer's value is no number", "the report fails"])
def test_a_run_that_raises_leaves_no_earlier_result_standing(monkeypatch, failure):
    """After a final run, an edit that made the next run raise left the final results.md on disk."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    out, text = run_main()
    assert out["complete"] is True and "INTERIM" not in text
    if failure == "reference.json does not read":
        (paths.DESIGN / "reference.json").write_text("MOCK not json")
    elif failure == "an answer's value is no number":
        write_public([{**r, "value": "MOCK"} if i == 0 else r for i, r in enumerate(rows)])
    else:
        monkeypatch.setattr(A, "report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("MOCK")))
    with pytest.raises(Exception):
        A.main()
    assert (paths.OUTPUTS / "results.md").read_text() == UNREAD_MD
    assert json.loads((paths.OUTPUTS / "results.json").read_text()) == {"complete": False, "interim": UNREAD_MD.split("**INTERIM.** ")[1].strip()}
    assert set(A.RESULTS) == {"results.md", "results.json"}


# --------------------------------------------------------------------------- E7: a proof with no receipt


@pytest.mark.parametrize("attestation", [PendingAttestation("http://mock.invalid"), PendingAttestation("https://"),
                                         PendingAttestation(""), UnknownAttestation(b"\x01" * 8, b"MOCK")])  # fmt: skip
def test_a_sha256_proof_with_no_receipt_or_bitcoin_attestation_gets_its_own_problem(capsys, attestation):
    write_manifest(registration.STIMULUS)
    mock_stamp(attestation)
    assert registration.stamp_problems() == [NO_ATTESTATION] and registration.stamped_digest() is None
    assert cli.main(["registration", "--check"]) == 1
    assert capsys.readouterr().out.startswith(f"Registration: NOT STAMPED: {NO_ATTESTATION}.\n")
    # A file that does not parse, or a proof of another hash, keeps the first problem.
    ots = registration.REGISTRATION / "SHA256SUMS.ots"
    ots.write_bytes(b"MOCK not a proof")
    assert registration.stamp_problems() == [NO_PROOF]
    with (registration.REGISTRATION / "SHA256SUMS").open("rb") as f:
        sha1 = DetachedTimestampFile.from_fd(OpSHA1(), f)
    sha1.timestamp.attestations.add(attestation)
    serialized = BytesSerializationContext()
    sha1.serialize(serialized)
    ots.write_bytes(serialized.getbytes())
    assert registration.stamp_problems() == [NO_PROOF]


# ---------------------------------------------------------------------------------- E8: the tables' headers


def misheaded(name: str, how: str) -> None:
    path = paths.OUTPUTS / name
    lines = path.read_text().splitlines(keepends=True)
    if how == "an extra column every row fills":
        lines = [line.rstrip("\n") + (",MOCK_extra\n" if i == 0 else ",MOCK\n") for i, line in enumerate(lines)]
    elif how == "three registered columns missing":
        reader = list(csv.reader(lines))
        keep = [i for i, c in enumerate(reader[0]) if c not in ("canary", "job_id", "prior_read", "problems", "tool_calls")]
        lines = [",".join(row[i] for i in keep) + "\n" for row in reader]
    elif how == "two columns swapped":
        reader = list(csv.reader(lines))
        a, b = (reader[0].index(c) for c in ("context", "attempt"))
        for row in reader:
            row[a], row[b] = row[b], row[a]
        lines = [",".join(row) + "\n" for row in reader]
    else:  # a byte-order mark before the header
        lines[0] = "﻿" + lines[0]
    path.write_text("".join(lines))


@pytest.mark.parametrize("name", ["answers.csv", "attempts.csv"])
@pytest.mark.parametrize("how", ["an extra column every row fills", "three registered columns missing", "two columns swapped",
                                 "a byte-order mark"])  # fmt: skip
def test_a_table_under_another_header_leaves_the_run_interim_and_never_raises(monkeypatch, name, how):
    """The analysis read each table by the header it carried, so a table whose header and rows both lacked
    a registered column counted as whole, and a missing prior_read column or a byte-order mark raised."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    misheaded(name, how)
    out, text = run_main()
    table = name.removesuffix(".csv")
    assert out["wrong_header"] == {"answers": table == "answers", "attempts": table == "attempts"} and out["complete"] is False
    n = len(rows) if table == "answers" else 1248
    assert out["rows_with_wrong_columns"] == {"answers": n if table == "answers" else 0, "attempts": n if table == "attempts" else 0}
    assert interim(text).endswith(f"the header of outputs/{name} differs from its registered columns. {RUNS_ONCE}")


def test_an_answers_table_under_another_header_with_no_rows_alone_leaves_the_run_interim(monkeypatch):
    """Every context stopped, so no answer belongs in the table and the rule fell back to six: the header
    is the only thing wrong, and it alone keeps the run interim."""
    public_tables(monkeypatch, [])
    with (paths.OUTPUTS / "attempts.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows({"context": r["context"], "attempt": k, "state": "failed"} for r in store.design_rows() for k in (1, 2, 3))
    (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": design.R_MAX, "decided_at": "MOCK-time"}))
    out, text = run_main()
    assert out["complete"] is True and out["design"]["stopped"] == 2496
    (paths.OUTPUTS / "answers.csv").write_text(",".join(collect.ANSWER_COLUMNS[:-1]) + "\n")
    out, text = run_main()
    assert out["wrong_header"] == {"answers": True, "attempts": False} and out["rows_with_wrong_columns"] == {"answers": 0, "attempts": 0}
    assert out["complete"] is False
    assert interim(text) == f"**INTERIM.** The header of outputs/answers.csv differs from its registered columns. {RUNS_ONCE}"


def test_a_header_with_its_registered_columns_reads_as_before():
    rows, cut, header = A.read_table(("\n".join([",".join(collect.ATTEMPT_COLUMNS), "MOCK" + "," * 13]) + "\n").encode(),
                                     collect.ATTEMPT_COLUMNS)  # fmt: skip
    assert (len(rows), cut, header) == (1, 0, True)
    assert A.read_table(b"", collect.ATTEMPT_COLUMNS) == ([], 0, False)


def test_missing_rows_and_rows_under_other_design_columns_are_two_reasons(monkeypatch):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    gone, moved = "opus-1.sol.alone.dem_53.0.r1", "opus-1.sol.alone.dem_47.0.r1"
    write_public([{**r, "wave": 1} if r["context"] == moved else r for r in rows if r["context"] != gone])
    out, text = run_main()
    assert out["tables"]["attempts_with_wrong_rows"] == 1 and out["rows_off_design"] == len(QUESTIONS)
    assert A.rows_off_design([{**rows[0], "context": "MOCK-unknown"}]) == 1  # a context the design lacks
    assert interim(text) == (
        "**INTERIM.** The answer and attempt tables disagree (1 passed attempts lack their answer rows or repeat one, 0 answer rows "
        f"come from no passed attempt); 3 answer rows differ from their context's design columns in design/contexts.csv. {RUNS_ONCE}"
    )


# --------------------------------------------------------------- E9: attestations that count for nothing

HOLDS = "Registration: the list matches its OpenTimestamps proof, which holds "


@pytest.mark.parametrize("attestations, first, other", [
    ([BitcoinBlockHeaderAttestation(900001), PendingAttestation("http://mock.invalid")],
     "a Bitcoin attestation at block 900001 (checked offline; `ots verify` checks it against that block's Merkle root).",
     "The proof also holds 1 attestation that counts for nothing"),
    ([BitcoinBlockHeaderAttestation(900001), UnknownAttestation(b"\x01" * 8, b"MOCK"), PendingAttestation("")],
     "a Bitcoin attestation at block 900001 (checked offline; `ots verify` checks it against that block's Merkle root).",
     "The proof also holds 2 attestations that count for nothing"),
    ([PendingAttestation("https://mock.invalid"), PendingAttestation("https://")],
     "only a calendar's pending receipt, with no Bitcoin attestation yet, so nothing in the proof dates the list yet "
     "(checked offline; no calendar asked).",
     "The proof also holds 1 attestation that counts for nothing"),
    ([BitcoinBlockHeaderAttestation(900001), PendingAttestation("https://mock.invalid")],
     "a Bitcoin attestation at block 900001 and a calendar's pending receipt (checked offline; `ots verify` checks the "
     "Bitcoin attestation against that block's Merkle root).", None),
])  # fmt: skip
def test_the_report_counts_the_attestations_that_count_for_nothing(capsys, attestations, first, other):
    write_manifest(("src/cutoff/jump.py",))
    mock_stamp(*attestations)
    lines = registration.describe(registration.changes())
    assert lines[0] == HOLDS + first
    rest = ": neither a Bitcoin attestation nor a calendar's receipt at an https address with a host."
    assert lines[1:] == ([other + rest] if other else []) + ["Every registered file matches the list, and the list covers every registered file."]
    assert cli.main(["registration", "--check"]) == 0 and capsys.readouterr().out == "\n".join(lines) + "\n"

"""Round 3: what completes an analysis, tables cut inside a row, the INTERIM sentence, the proof gate, and
`cutoff registration --check` with no list. Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import builtins
import csv
import io
import json
import os
from collections import Counter
from pathlib import Path

import pytest
from mock import mock_rows
from opentimestamps.core.notary import BitcoinBlockHeaderAttestation, PendingAttestation, UnknownAttestation
from opentimestamps.core.op import OpSHA1
from opentimestamps.core.serialize import BytesSerializationContext
from opentimestamps.core.timestamp import DetachedTimestampFile
from test_analysis import LATE, in_range, public_tables, wave_1_passed, write_public
from test_bookkeeping import REAL_REGISTRATION_PROBLEMS, mock_stamp, pass_one, ready, write_manifest  # noqa: F401

from cutoff import analysis as A
from cutoff import cli, collect, design, dispatch, paths, power, registration, store
from cutoff.jump import BINARY, QUESTIONS, SCALE

RUNS_ONCE = ("The registered analysis runs once, when no context stays open, the answer and attempt tables are whole and "
             "agree, and the rule's record stands; nothing below is a registered result.")  # fmt: skip
NO_PROOF = "SHA256SUMS.ots does not read as an OpenTimestamps proof of a SHA-256"
NO_ATTESTATION = "SHA256SUMS.ots holds neither a calendar's receipt at an https address with a host nor a Bitcoin attestation"


def write_attempts(states=None):
    """MOCK outputs/attempts.csv: each base context's attempts, one `passed` unless `states` gives others."""
    states = states or {}
    with (paths.OUTPUTS / "attempts.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in store.design_rows():
            if r["replicate"] <= design.R_BASE:
                for k, state in enumerate(states.get(r["context"], ("passed",)), 1):
                    w.writerow({"context": r["context"], "attempt": k, "state": state})


def settled(monkeypatch, rows, record=3):
    """MOCK public tables in which every base context has passed, beside the replicate rule's record."""
    public_tables(monkeypatch, rows)
    write_public(rows)
    if record is not None:
        (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": record, "decided_at": "MOCK-time"}))


def run_main():
    assert A.main() == 0
    both = json.loads((paths.OUTPUTS / "results.json").read_text())
    for key in ("replicates", "design", "replicate_rule", "tables", "rows_with_wrong_columns", "complete"):
        assert both["strict"][key] == both["main"][key]  # the strict block stands as the main one does
    return both["main"], (paths.OUTPUTS / "results.md").read_text()


def interim(text: str) -> str:
    """The INTERIM paragraph of a report."""
    return next(line for line in text.splitlines() if line.startswith("**INTERIM.**"))


# ------------------------------------------------------------------------------------- what completes a run


def test_answer_rows_of_no_passed_attempt_leave_a_finished_run_interim(monkeypatch):
    """Every context has passed or stopped, the record stands and every passed attempt has its rows, but
    the answers table still holds a stopped context's failed answer. Those rows alone keep the run interim."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    stopped = "opus-1.sol.alone.dem_53.0.r1"
    write_attempts({stopped: ("failed",) * 3})
    out, text = run_main()
    assert out["design"] == {"passed": 1247, "stopped": 1, "due": 0, "live": 0, "review": 0, "open": 0}
    assert out["replicate_rule"]["agree"] is True and out["replicate_rule"]["used"] == out["replicate_rule"]["recorded"] == 3
    assert out["tables"] == {"passed_attempts": 1247, "attempts_with_wrong_rows": 0, "rows_without_attempt": len(QUESTIONS)}
    assert out["complete"] is False
    assert interim(text) == ("**INTERIM.** The answer and attempt tables disagree (0 passed attempts lack their answer rows or "
                             f"repeat one, 3 answer rows come from no passed attempt). {RUNS_ONCE}")  # fmt: skip
    # Without those rows the same tables give the registered run.
    write_public([r for r in rows if r["context"] != stopped])
    write_attempts({stopped: ("failed",) * 3})
    out, text = run_main()
    assert out["complete"] is True and out["contexts"] == 1247 and "INTERIM" not in text


def test_a_failed_attempts_rows_never_stand_in_for_the_passed_attempts(monkeypatch):
    """A context failed once and passed on its second attempt, and the answers table holds only the failed
    attempt's rows: one passed attempt lacks its rows, and three rows come from no passed attempt."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    retried = "opus-1.sol.alone.dem_53.0.r1"
    write_attempts({retried: ("failed", "passed")})  # the MOCK rows carry attempt 1
    out, _ = run_main()
    assert out["design"]["open"] == 0 and out["complete"] is False
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 1, "rows_without_attempt": len(QUESTIONS)}
    # With the passed attempt's rows beside them, only the failed attempt's rows are out of place.
    write_public(rows + [{**r, "attempt": 2} for r in rows if r["context"] == retried])
    write_attempts({retried: ("failed", "passed")})
    out, _ = run_main()
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": len(QUESTIONS)}
    assert out["complete"] is False


def test_a_record_written_after_the_reading_never_enters_it(monkeypatch):
    """A tick can write the rule's record while the analysis runs. The run read no record, so it counts
    three contexts a share and stays interim; it never sets the later record beside the earlier tables."""
    rows = in_range(mock_rows(sd=10.0))
    settled(monkeypatch, rows, record=None)
    rule = A.rule_now()[0]
    assert rule >= 4
    real = A.read_tables

    def read_then_tick():
        out = real()
        (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": rule, "decided_at": "MOCK-time"}))
        return out

    monkeypatch.setattr(A, "read_tables", read_then_tick)
    out, text = run_main()
    assert out["replicate_rule"] == {"used": 3, "recorded": None, "decided_at": None, "wave_1_finished": True, "rule_now": rule,
                                     "agree": False}  # fmt: skip
    assert out["design"]["open"] == 0 and out["complete"] is False
    assert interim(text) == f"**INTERIM.** The replicate rule's record is missing or disagrees with the rule. {RUNS_ONCE}"


def test_a_run_that_counts_another_number_of_contexts_than_the_record_says_is_interim(monkeypatch):
    """The record says four a share and the rule still gives four, but the analysis counted three, where
    every context has passed. Completion checks the number it used against the record, not only the
    record against the rule."""
    rows = in_range(mock_rows(sd=10.0))
    settled(monkeypatch, rows, record=None)
    rule = A.rule_now()[0]
    assert rule >= 4
    (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": rule, "decided_at": "MOCK-time"}))
    monkeypatch.setattr(A, "replicates_used", lambda record: design.R_BASE)
    out, text = run_main()
    assert out["replicate_rule"]["used"] == 3 and out["replicate_rule"]["recorded"] == rule and out["replicate_rule"]["agree"] is True
    assert out["design"]["open"] == 0 and out["tables"]["attempts_with_wrong_rows"] == out["tables"]["rows_without_attempt"] == 0
    assert out["complete"] is False
    assert interim(text) == (f"**INTERIM.** The analysis counts 3 contexts a share where the replicate rule's record says {rule}. "
                             f"{RUNS_ONCE}")  # fmt: skip


def test_main_opens_each_table_once(monkeypatch):
    """Every number of a run comes from one reading: a second open of a table could show a later
    collection, or a record a tick wrote meanwhile."""
    settled(monkeypatch, mock_rows(sd=1.0))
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
        out, _ = run_main()
    assert out["complete"] is True
    tables = ("answers.csv", "attempts.csv", "replicates.json", "contexts.csv", "reference.json")
    assert {name: opened[name] for name in tables} == dict.fromkeys(tables, 1)


def test_the_tables_collect_writes_pass_every_completion_check(monkeypatch):
    """The checks on whole rows and on the design's columns must take the real writer's tables as they
    come, or no run could ever be the registered one."""
    rows = mock_rows(sd=1.0)
    by_context: dict = {}
    for r in rows:
        by_context.setdefault(r["context"], []).append(r)
    for cid, own in by_context.items():  # a MOCK private store: one passed attempt and its answer for each base context
        values: dict = {q: {} for q in QUESTIONS}
        for r in own:
            v = r["value"]
            values[r["question"]][r["key"]] = v / SCALE[r["question"]] if r["question"] in BINARY else [v - 4, v - 2, v, v + 2, v + 4]
        folder = store.contexts_dir() / cid / "a1"
        folder.mkdir(parents=True)
        (folder / "answer.json").write_text(json.dumps({"values": values}))
        store.write_meta({"context": cid, "attempts": [{"attempt": 1, "state": "passed", "job_id": "MOCK-1"}]})
    settled(monkeypatch, [])
    assert collect.write_tables() == (len(rows), 1248)
    out, text = run_main()
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
    assert out["rows_with_wrong_columns"] == {"answers": 0, "attempts": 0}
    assert out["complete"] is True and out["contexts"] == 1248 and "INTERIM" not in text


# -------------------------------------------------------------------------------- a table cut inside a row


def cut_last_row(name: str, column: str, columns: list[str], keep: int) -> None:
    """Cut the table inside its last row: after `keep` characters of that row's `column`."""
    path = paths.OUTPUTS / name
    lines = path.read_text().splitlines(keepends=True)
    fields = lines[-1].rstrip("\r\n").split(",")
    at = columns.index(column)
    path.write_text("".join(lines[:-1]) + ",".join(fields[:at] + [fields[at][:keep]]))


def append_to(name: str, text: str, to_last_row: bool = False) -> None:
    path = paths.OUTPUTS / name
    body = path.read_text()
    path.write_text((body.rstrip("\r\n") if to_last_row else body) + text)


CUTS = {
    "answers.csv cut inside its last value": (lambda: cut_last_row("answers.csv", "value", collect.ANSWER_COLUMNS, 4), (1, 0)),
    "answers.csv cut before its last value": (lambda: cut_last_row("answers.csv", "key", collect.ANSWER_COLUMNS, 3), (1, 0)),
    "a piece of a row after answers.csv": (lambda: append_to("answers.csv", "opus-1.sol.alone.dem_53.0.r1,opus-1,opus"), (1, 0)),
    "an answer row with an extra column": (lambda: append_to("answers.csv", ",MOCK-extra\n", to_last_row=True), (1, 0)),
    "attempts.csv cut inside its last state": (lambda: cut_last_row("attempts.csv", "state", collect.ATTEMPT_COLUMNS, 3), (0, 1)),
    "an attempt row with an extra column": (lambda: append_to("attempts.csv", ",MOCK-extra\n", to_last_row=True), (0, 1)),
}


@pytest.mark.parametrize("cut", CUTS)
def test_a_row_with_a_missing_or_extra_column_leaves_the_run_interim(monkeypatch, cut):
    """`csv.DictReader` fills a short row with None and keeps a long row's extra fields aside, so a table
    cut inside its last row read as whole, with that row's value cut too. Such a row enters no number,
    and the run stays interim and says so."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    out, _ = run_main()
    assert out["complete"] is True and out["rows_with_wrong_columns"] == {"answers": 0, "attempts": 0}
    edit, (answers, attempts) = CUTS[cut]
    edit()
    out, text = run_main()
    assert out["rows_with_wrong_columns"] == {"answers": answers, "attempts": attempts}
    assert out["complete"] is False
    reason = (f"the answer and attempt tables hold cut rows ({answers} answer row{'s' if answers != 1 else ''} and {attempts} "
              f"attempt row{'s' if attempts != 1 else ''} with a missing or extra column)")  # fmt: skip
    assert reason in interim(text).lower() and interim(text).endswith(RUNS_ONCE)
    if cut == "a piece of a row after answers.csv":
        # Every whole row still stands, so nothing else fails: the cut row alone keeps the run interim. It could be
        # one of wave 1's, so the rule's record stands unchecked while it lasts (analysis-c).
        assert out["design"]["open"] == 0 and out["replicate_rule"]["agree"] is None and out["contexts"] == 1248
        assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
        assert interim(text) == f"**INTERIM.** {reason.capitalize()}. {RUNS_ONCE}"
    elif answers:
        assert out["tables"]["attempts_with_wrong_rows"] == 1  # the cut row counts as no answer of its attempt
    else:
        assert out["design"]["open"] == 1  # the cut row counts as no attempt of its context


def test_load_and_the_replicate_rule_refuse_a_table_with_a_cut_row(monkeypatch, capsys):
    """Outside the analysis's own INTERIM report, nothing computes from a table that holds a cut row: the
    rule would otherwise write its record, once and for good, from wave 1 without that row."""
    wave_1_passed()
    public_tables(monkeypatch, mock_rows(sd=1.0))
    append_to("answers.csv", ",MOCK-extra\n", to_last_row=True)
    with pytest.raises(ValueError, match="1 row with a missing or extra column"):
        A.load()
    assert A.write_replicates() == 1
    assert "outputs/answers.csv holds 1 row with a missing or extra column: run `cutoff collect` first" in capsys.readouterr().out
    assert not (paths.DESIGN / "replicates.json").exists()


# ----------------------------------------------------------------------------------- the INTERIM sentence


def test_the_interim_sentence_names_the_table_condition_when_only_the_tables_disagree(monkeypatch):
    """With no context open and the record standing, the sentence used to say the analysis runs once
    'when no context stays open and the rule's record stands', as if the run were the registered one."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    write_public([r for r in rows if r["context"] not in LATE])
    out, text = run_main()
    assert out["design"]["open"] == 0 and out["replicate_rule"]["agree"] is True and out["complete"] is False
    assert interim(text) == ("**INTERIM.** The answer and attempt tables disagree (3 passed attempts lack their answer rows or "
                             f"repeat one, 0 answer rows come from no passed attempt). {RUNS_ONCE}")  # fmt: skip
    assert "when no context stays open and the rule's record stands" not in text


def test_the_interim_sentence_names_every_condition_that_failed(monkeypatch):
    """Contexts still run, the record disagrees with the rule, a passed attempt lacks its rows and a row
    is cut: the sentence names all four. Analysis-c: a cut row could be one of wave 1's, so the rule's record
    stands unchecked while it lasts, and the sentence names the other three; once the row is whole again, it
    names the record too."""
    rows = in_range(mock_rows(sd=10.0))
    settled(monkeypatch, rows, record=3)
    assert A.rule_now()[0] >= 4
    write_public([r for r in rows if r["context"] not in LATE[:2]], live=LATE[2:])
    append_to("answers.csv", "opus-1.sol")
    out, text = run_main()
    assert out["complete"] is False and out["replicate_rule"]["agree"] is None
    assert interim(text) == (
        "**INTERIM.** 1 context remains open (0 due, 1 running, 0 awaiting the reading); the answer and attempt tables "
        "disagree (2 passed attempts lack their answer rows or repeat one, 3 answer rows come from no passed attempt); the "
        "answer and attempt tables hold cut rows (1 answer row and 0 attempt rows with a missing or extra column). "
        f"{RUNS_ONCE}"
    )
    path = paths.OUTPUTS / "answers.csv"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))  # the cut row goes
    out, text = run_main()
    assert out["replicate_rule"]["agree"] is False
    assert interim(text) == (
        "**INTERIM.** 1 context remains open (0 due, 1 running, 0 awaiting the reading); the replicate rule's record is "
        "missing or disagrees with the rule; the answer and attempt tables disagree (2 passed attempts lack their answer "
        f"rows or repeat one, 3 answer rows come from no passed attempt). {RUNS_ONCE}"
    )


# ------------------------------------------------------------------------------ the design's own columns


def test_answer_rows_whose_design_columns_differ_from_the_design_leave_the_run_interim(monkeypatch):
    """A hand edit of the `replicate` column on eighteen passed contexts' rows dropped a file from the
    difference while the tables still agreed by context, attempt, question and share."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    edited = {r["context"] for r in rows if r["file"] == "opus-1" and r["family"] == "sol" and r["arm"] == "alone"}
    assert len(edited) == 18
    write_public([{**r, "replicate": 9} if r["context"] in edited else r for r in rows])
    out, text = run_main()
    assert out["contexts"] == 1230 and out["design"]["passed"] == 1248 and out["design"]["open"] == 0
    # Round 7: the rows are all there, under the wrong design columns, and the sentence says so as its own reason.
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
    assert out["rows_off_design"] == 18 * len(QUESTIONS)
    assert out["complete"] is False
    assert interim(text) == f"**INTERIM.** 54 answer rows differ from their context's design columns in design/contexts.csv. {RUNS_ONCE}"


@pytest.mark.parametrize(
    "column, value",
    [("file", "opus-3"), ("source_family", "sol"), ("family", "opus"), ("arm", "told"), ("cell", "dem_47.0"), ("replicate", 2),
     ("wave", 1)],
)  # fmt: skip
def test_table_agreement_checks_each_design_column_of_an_answer_row(column, value):
    rows = [r for r in mock_rows(sd=1.0, labels=("opus-1",), families=("sol",)) if r["arm"] == "alone"]
    attempts = {c: [{"attempt": "1", "state": "passed"}] for c in {r["context"] for r in rows}}
    assert A.table_agreement(rows, attempts) == {"passed_attempts": 18, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
    victim = "opus-1.sol.alone.dem_53.0.r1"
    assert all(r[column] != value for r in rows if r["context"] == victim)
    edited = [{**r, column: value} if r["context"] == victim else r for r in rows]
    # Round 7: the design columns are their own check; the rows still stand in for their attempt's answers.
    assert A.rows_off_design(rows) == 0 and A.rows_off_design(edited) == len(QUESTIONS)
    assert A.table_agreement(edited, attempts) == {"passed_attempts": 18, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}


# -------------------------------------------------------------------------------------------- the proof

NO_RECEIPT = {
    "an empty URI": "",
    "a URI with no scheme": "x",
    "a host with no scheme": "mock.invalid",
    "an http URI": "http://mock.invalid",
    "an https URI with no host": "https://",
    "an https URI with a path and no host": "https:///digest",
    "an https URI with a port and no host": "https://:443",
}


REFUSED = [*NO_RECEIPT, "a byte after the proof", "the proof twice", "only an attestation of an unknown type", "a SHA-1 proof"]


@pytest.mark.parametrize("proof", REFUSED)
def test_dispatch_refuses_a_proof_with_no_receipt_or_with_bytes_after_it(ready, monkeypatch, capsys, proof):  # noqa: F811
    """The gate took any pending attestation as a calendar's receipt, even one with an empty URI. A
    receipt names its calendar by an https URI with a host; a proof must also end where it ends, hold
    an attestation of a kind the gate knows, and commit to a SHA-256."""
    monkeypatch.setattr(dispatch, "registration_problems", REAL_REGISTRATION_PROBLEMS)
    pass_one("opus"), pass_one("sol")
    write_manifest(registration.STIMULUS)
    ots = registration.REGISTRATION / "SHA256SUMS.ots"
    if proof in NO_RECEIPT:
        mock_stamp(PendingAttestation(NO_RECEIPT[proof]))
    elif proof == "only an attestation of an unknown type":
        mock_stamp(UnknownAttestation(b"\x01" * 8, b"MOCK"))
    elif proof == "a SHA-1 proof":
        with (registration.REGISTRATION / "SHA256SUMS").open("rb") as f:
            sha1 = DetachedTimestampFile.from_fd(OpSHA1(), f)
        sha1.timestamp.attestations.add(PendingAttestation("https://mock.invalid"))
        serialized = BytesSerializationContext()
        sha1.serialize(serialized)
        ots.write_bytes(serialized.getbytes())
    else:
        mock_stamp()
        assert registration.stamp_problems() == []
        ots.write_bytes(ots.read_bytes() + b"\x00" if proof == "a byte after the proof" else ots.read_bytes() * 2)
    # Round 7: a proof of a SHA-256 that holds no receipt and no Bitcoin attestation gets its own problem.
    problem = NO_ATTESTATION if proof in NO_RECEIPT or proof == "only an attestation of an unknown type" else NO_PROOF
    assert registration.stamped_digest() is None and registration.stamp_problems() == [problem]
    assert cli.main(["registration", "--check"]) == 1
    assert f"Registration: NOT STAMPED: {problem}." in capsys.readouterr().out
    assert dispatch.main() == 1 and ready == []
    out = capsys.readouterr().out
    assert out.startswith("refusing to dispatch: ") and "sent" not in out
    mock_stamp()
    assert dispatch.main() == 0 and len(ready) == 2 * dispatch.MAX_IN_FLIGHT


@pytest.mark.parametrize("uri", ["https://mock.invalid", "https://alice.btc.calendar.opentimestamps.org", "HTTPS://mock.invalid/x"])
def test_a_pending_attestation_with_an_https_uri_and_a_host_is_a_receipt(uri):
    write_manifest(registration.STIMULUS)
    mock_stamp(PendingAttestation(uri))
    assert registration.attestations() == {"pending": 1, "bitcoin": [], "other": 0} and registration.stamp_problems() == []


def test_a_pending_attestation_that_names_no_calendar_counts_for_nothing_beside_a_bitcoin_one():
    write_manifest(registration.STIMULUS)
    mock_stamp(PendingAttestation(""), PendingAttestation("https://mock.invalid"), BitcoinBlockHeaderAttestation(900001))
    assert registration.attestations() == {"pending": 1, "bitcoin": [900001], "other": 1} and registration.stamp_problems() == []
    mock_stamp(PendingAttestation(""), BitcoinBlockHeaderAttestation(900001))
    assert registration.attestations() == {"pending": 0, "bitcoin": [900001], "other": 1} and registration.stamp_problems() == []


HOLDS = "Registration: the list matches its OpenTimestamps proof, which holds "
RECEIPTS = [PendingAttestation(f"https://{name}.mock.invalid") for name in ("a", "b", "c")]


@pytest.mark.parametrize(
    "attestations, words",
    [
        (RECEIPTS[:1], "only a calendar's pending receipt, with no Bitcoin attestation yet, so nothing in the proof dates "
                       "the list yet (checked offline; no calendar asked)."),
        (RECEIPTS, "only 3 pending calendar receipts, with no Bitcoin attestation yet, so nothing in the proof dates the "
                   "list yet (checked offline; no calendar asked)."),
        ([BitcoinBlockHeaderAttestation(900001)],
         "a Bitcoin attestation at block 900001 (checked offline; `ots verify` checks it against that block's Merkle root)."),
        ([BitcoinBlockHeaderAttestation(900001), PendingAttestation("")],
         "a Bitcoin attestation at block 900001 (checked offline; `ots verify` checks it against that block's Merkle root)."),
        ([BitcoinBlockHeaderAttestation(900001), *RECEIPTS[:1]],
         "a Bitcoin attestation at block 900001 and a calendar's pending receipt (checked offline; `ots verify` checks the "
         "Bitcoin attestation against that block's Merkle root)."),
        ([BitcoinBlockHeaderAttestation(900002), BitcoinBlockHeaderAttestation(900001), *RECEIPTS[:2]],
         "Bitcoin attestations at blocks 900001 and 900002 and 2 pending calendar receipts (checked offline; `ots verify` "
         "checks each Bitcoin attestation against its block's Merkle root)."),
        ([BitcoinBlockHeaderAttestation(h) for h in (900003, 900001, 900002)],
         "Bitcoin attestations at blocks 900001, 900002 and 900003 (checked offline; `ots verify` checks each against its "
         "block's Merkle root)."),
    ],
)  # fmt: skip
def test_the_report_names_each_kind_of_attestation_the_proof_holds(capsys, attestations, words):
    """With a Bitcoin attestation and a calendar's receipt the line named only Bitcoin, and two blocks
    read 'a Bitcoin attestation at block 900001, 900002'."""
    write_manifest(("src/cutoff/jump.py",))
    mock_stamp(*attestations)
    assert registration.describe(registration.changes())[0] == HOLDS + words
    assert cli.main(["registration", "--check"]) == 0 and HOLDS + words in capsys.readouterr().out


# ------------------------------------------------------------------------------ --check with no list


def write_table(name: str, columns: list[str], rows: int) -> None:
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (paths.OUTPUTS / name).open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows({"context": "opus-9.sol.told.dem_50.5.r1", "attempt": 1} for _ in range(rows))


NONE_FOUND = "Registration: none found (prereg/registration/SHA256SUMS is missing)"
SENT = "outputs/ lists contexts that went out, and dispatch sends none without the list and its proof"


@pytest.mark.parametrize("tables", ["no tables", "tables with a header and no row"])
def test_check_passes_with_no_list_while_no_context_has_gone_out(capsys, tables):
    """CI checks the registration before the stamp exists: no list, no proof, and nothing sent."""
    if tables != "no tables":
        write_table("attempts.csv", collect.ATTEMPT_COLUMNS, 0), write_table("answers.csv", collect.ANSWER_COLUMNS, 0)
    ch = registration.changes()
    assert ch == {"registered": False, "stamped": False, "stamp_problems": [], "changed": []} and registration.unrecorded(ch) == []
    assert cli.main(["registration", "--check"]) == 0 and capsys.readouterr().out == NONE_FOUND + ".\n"


@pytest.mark.parametrize("table, columns", [("attempts.csv", collect.ATTEMPT_COLUMNS), ("answers.csv", collect.ANSWER_COLUMNS)])
def test_check_fails_without_the_list_or_its_proof_once_a_context_has_gone_out(capsys, table, columns):
    """After the stamp and the first dispatch, removing both the list and its proof left `--check` green.
    A row in either public table shows a context went out, which takes both files."""
    write_table("attempts.csv", collect.ATTEMPT_COLUMNS, 0), write_table("answers.csv", collect.ANSWER_COLUMNS, 0)
    write_table(table, columns, 1)
    ch = registration.changes()
    assert ch == {"registered": False, "stamped": False, "stamp_problems": [SENT], "changed": []}
    assert registration.unrecorded(ch) == [SENT]
    assert cli.main(["registration", "--check"]) == 1 and capsys.readouterr().out == f"{NONE_FOUND}, though {SENT}.\n"
    assert cli.main(["registration"]) == 0  # the plain report never fails
    capsys.readouterr()
    # The list without its proof fails too, and the proof without its list; both together pass.
    write_manifest(registration.STIMULUS)
    assert cli.main(["registration", "--check"]) == 1 and "NOT STAMPED: the registration has no OpenTimestamps stamp" in capsys.readouterr().out
    mock_stamp()
    assert cli.main(["registration", "--check"]) == 0
    (registration.REGISTRATION / "SHA256SUMS").unlink()
    assert cli.main(["registration", "--check"]) == 1
    assert f"Registration: the proof stands without its list (prereg/registration/SHA256SUMS is missing), though {SENT}.\n" in capsys.readouterr().out


def test_the_analysis_reports_a_missing_list_from_its_own_reading_of_the_tables(monkeypatch):
    """`cutoff analyze` runs with or without a list, and says when contexts went out with none to show."""
    settled(monkeypatch, mock_rows(sd=1.0))
    out, text = run_main()
    reg = json.loads((paths.OUTPUTS / "results.json").read_text())["registration"]
    assert reg == {"registered": False, "stamped": False, "stamp_problems": [SENT], "changed": []}
    assert f"{NONE_FOUND}, though {SENT}." in text and out["complete"] is True
    # The registration's own check reads the tables itself, and what the analysis hands it wins.
    assert registration.changes(sent=False)["stamp_problems"] == [] and registration.changes()["stamp_problems"] == [SENT]


# --------------------------------------------------------------------------------------- the planning table


def test_the_planning_table_names_both_assumptions_behind_the_grid_spread():
    """The ERCOT table's header named one of the two assumptions that the Talarico section names."""
    header = power.table().split("\n")[4]
    assert header == (
        "Margin 5 points; 16 evidence files; grid jumps assumed to vary as much as sqrt(S) times the within-cell spread (as "
        "if a grid context's six answers varied independently, and an answer at a cell spread as much in the grid arm as in "
        "the isolated arms)."
    )
    assert (paths.ROOT / "outputs" / "power.md").read_text() == power.table()

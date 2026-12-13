"""Fix run 8, wave 2, unit analysis-b: a record above the rule holds wave 3 in dispatch; the analysis recomputes the rule
on the rows that count, so a bad value or a context passed twice adds only its own INTERIM reason; the wording of
dispatch's unchecked line; `in_range`'s docstring; and a record path that is not a regular file. Every record here is
MOCK; no test starts a command."""

from __future__ import annotations

import csv
import os
import signal
from contextlib import contextmanager

import pytest
from mock import mock_rows
from test_analysis import in_range
from test_r3_analysis import RUNS_ONCE, interim, run_main, settled, write_attempts
from test_r7_analysis import UNREAD_WORDS
from test_r8_analysis import WAVE_3_DISAGREES, WAVE_3_HELD, wave_1_ready, wave_3_metas

from cutoff import analysis as A
from cutoff import collect, design, dispatch, paths, store
from cutoff.jump import KEYS, QUESTIONS

ERCOT = "ercot_pause_lifted"
WAVE_3_UNCHECKED = ("holding wave 3: wave 1 has not finished, or its rows do not pass the replicate rule's checks, so "
                    "design/replicates.json cannot be checked against the rule")  # fmt: skip
BAD_VALUE = "1 answer row holds a value that is not a finite number in its question's registered range"
UNCHECKED = ("**The replicate rule's record says 3 (decided MOCK-time), but wave 1's rows do not pass the rule's checks, "
             "so the record cannot be checked against the rule now.**")


class Blocked(Exception):
    """Not an OSError, so no `except OSError` in the code under test can take it for an unreadable file."""


@contextmanager
def no_longer_than(seconds: float):
    """Fail, instead of hanging, when the code under test waits on a file."""

    def stop(signum, frame):
        raise Blocked(f"blocked for {seconds} s")

    old = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ------------------------------------------------------------------ a record above the rule (dispatch)


def test_a_record_above_the_rule_holds_wave_3(monkeypatch, capsys):
    """The verifier's mutant `rule > record` passed every earlier test: a record of six where wave 1's rows give
    three must hold wave 3 too, not open replicates four to six."""
    wave_1_ready(monkeypatch, sd=1.0, record=6)
    assert A.rule_now()[0] == design.R_BASE
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_DISAGREES + "\n"
    assert {r["wave"] for r in dispatch.eligible(store.design_rows(), wave_3_metas())} == set()
    capsys.readouterr()
    assert A.replicate_record(6, A.read_tables())["agree"] is False  # analysis applies the same check


# --------------------------------------------------- the rule on the rows that count: one reason each


def first_wave_1_ercot(rows) -> int:
    return next(i for i, r in enumerate(rows) if r["wave"] == 1 and r["question"] == ERCOT)


def write_answers(rows) -> None:
    """MOCK outputs/answers.csv from `rows`, leaving outputs/attempts.csv as it stands."""
    with (paths.OUTPUTS / "answers.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ANSWER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


BAD = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf"), "a number too large": "1e400",
       "a value far past its range": 1000.0}  # fmt: skip


@pytest.mark.parametrize("bad", BAD)
def test_a_bad_wave_1_value_adds_only_its_own_interim_reason(monkeypatch, bad):
    """Verifier (wave 1): a NaN or far-off wave-1 value counted for nothing in the numbers, yet the rule was
    recomputed on every row, gave six, and added "the record is missing or disagrees" beside the value's own
    reason. Records-c (wave 3): such rows do not pass the rule's gate, so the record stands unchecked, and the
    value's own reason is the only one."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    i = first_wave_1_ercot(rows)
    write_answers([{**r, "value": BAD[bad]} if j == i else r for j, r in enumerate(rows)])
    assert A.rule_now()[0] != 3  # the rule on every row of the table would disagree with the record
    out, text = run_main()
    rule = out["replicate_rule"]
    assert (rule["recorded"], rule["rule_now"], rule["agree"]) == (3, None, None)
    assert out["values_out_of_range"] == 1 and out["complete"] is False
    assert interim(text) == f"**INTERIM.** {BAD_VALUE}. {RUNS_ONCE}"
    assert UNCHECKED in text


def wave_1_grid_r1(rows) -> list[str]:
    """Wave 1's first grid context of each file and family."""
    return sorted({r["context"] for r in rows if r["wave"] == 1 and r["arm"] == "grid" and r["replicate"] == 1})


def shifted(rows, contexts, attempt: int) -> list[dict]:
    """The rows of `contexts` again under `attempt`, with their ERCOT answers above 50% thirty points higher:
    a grid jump thirty points off, every value still in its range."""
    up = set(KEYS[3:])
    out = [{**r, "attempt": attempt, "value": r["value"] + (30.0 if r["key"] in up and r["question"] == ERCOT else 0.0)}
           for r in rows if r["context"] in contexts]  # fmt: skip
    assert all(A.in_range(r) for r in out)
    return out


def test_a_wave_1_context_passed_twice_adds_only_its_own_interim_reason(monkeypatch):
    """A second passed attempt's rows keep the run interim for that reason alone; the record stands unchecked
    (analysis-c: a context passed twice fails the rule's gate, so neither attempt's rows can check it)."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    twice = wave_1_grid_r1(rows)
    assert len(twice) == 4
    write_answers(rows + shifted(rows, twice, attempt=2))
    write_attempts({cid: ("passed", "passed") for cid in twice})
    assert A.rule_now()[0] != 3  # with both attempts' rows the rule would disagree with the record
    out, text = run_main()
    rule = out["replicate_rule"]
    assert (rule["recorded"], rule["rule_now"], rule["agree"]) == (3, None, None)
    assert out["tables"]["attempts_with_wrong_rows"] == out["tables"]["rows_without_attempt"] == 0
    assert out["contexts_passed_twice"] == 4 and out["complete"] is False
    assert interim(text) == f"**INTERIM.** 4 contexts hold more than one passed attempt. {RUNS_ONCE}"


def test_a_failed_attempts_wave_1_rows_add_only_the_tables_reason(monkeypatch):
    """Sibling: a failed attempt's rows beside the passed attempt's come from no passed attempt. The tables'
    disagreement names them, and the record stands unchecked (analysis-c)."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    retried = wave_1_grid_r1(rows)
    passed = [{**r, "attempt": 2} if r["context"] in retried else r for r in rows]
    failed = shifted(rows, retried, attempt=1)
    write_answers(passed + failed)
    write_attempts({cid: ("failed", "passed") for cid in retried})
    assert A.rule_now()[0] != 3
    out, text = run_main()
    rule = out["replicate_rule"]
    assert (rule["recorded"], rule["rule_now"], rule["agree"]) == (3, None, None)
    assert out["tables"]["rows_without_attempt"] == len(failed) == len(retried) * len(KEYS) * len(QUESTIONS)
    assert interim(text) == ("**INTERIM.** The answer and attempt tables disagree (0 passed attempts lack their answer rows or "
                             f"repeat one, {len(failed)} answer rows come from no passed attempt). {RUNS_ONCE}")  # fmt: skip


@pytest.mark.parametrize("sd", [1.0, 10.0, 20.0])
def test_the_rows_that_count_keep_the_record_agreeing_on_the_tables_it_came_from(monkeypatch, capsys, sd):
    """On the tables the rule's own gate let through, unchanged, the recomputed rule gives the record's number at
    every spread."""
    wave_1_ready(monkeypatch, sd=sd, record=None)
    assert A.write_replicates() == 0
    capsys.readouterr()
    recorded = A.load_record()[0]["replicates"]
    rule = A.replicate_record(recorded, A.read_tables())
    assert (rule["rule_now"], rule["agree"]) == (recorded, True)


# ------------------------------------------------------------------------------ dispatch's unchecked line


@pytest.mark.parametrize("state", ["review", "submitted"])
def test_the_unchecked_line_says_wave_1_may_not_have_finished(monkeypatch, capsys, state):
    """Verifier (wave 1): the line said wave 1's rows in outputs/ fail the checks when the only cause was a wave-1
    context still awaiting its reading. Sibling: one still running."""
    assert dispatch.WAVE_3_UNCHECKED == WAVE_3_UNCHECKED
    wave_1_ready(monkeypatch, sd=1.0, record=None)
    assert A.write_replicates() == 0
    capsys.readouterr()
    cid = next(r["context"] for r in store.design_rows() if r["wave"] == 1)
    store.write_meta({"context": cid, "attempts": [{"attempt": 1, "state": state}]})
    assert A.wave_1_gate()[2].startswith("the first batch has not finished")
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_UNCHECKED + "\n"


# ------------------------------------------------------------------------------------- in_range's docstring


def test_in_range_says_which_comparisons_each_non_finite_value_fails():
    """Verifier (wave 1): the docstring said Infinity and -Infinity fail both comparisons; each fails one."""
    assert "NaN fails both comparisons; an infinity fails one." in A.in_range.__doc__
    assert "fail both comparisons" not in A.in_range.__doc__.replace("NaN fails both comparisons", "")
    lo, hi = A.RANGE[ERCOT][0] - A.SLACK, A.RANGE[ERCOT][1] + A.SLACK
    for value, fails in ((float("nan"), 2), (float("inf"), 1), (float("-inf"), 1)):
        assert (not lo <= value) + (not value <= hi) == fails
        assert A.in_range({"question": ERCOT, "value": value}) is False


# ------------------------------------------------- a record path that is not a regular file never blocks


def open_fds() -> int:
    return len(os.listdir("/dev/fd"))


def unreadable_in_both(capsys) -> None:
    """The record reads as unreadable to analysis and to dispatch, without waiting on the file, leaving no file open."""
    before = open_fds()
    with no_longer_than(2.0):
        assert A.load_record() == (None, "unreadable", None)
        assert A.read_tables()["record_file"] == "unreadable"
        assert dispatch.replicates_allowed() == design.R_BASE
        assert capsys.readouterr().out == WAVE_3_HELD + "\n"
    with no_longer_than(60.0):  # the whole analysis, which takes a few seconds
        out, text = run_main()
        assert out["record_file"] == "unreadable" and out["complete"] is False
        assert interim(text) == f"**INTERIM.** {UNREAD_WORDS.capitalize()}. {RUNS_ONCE}"
        capsys.readouterr()
        assert A.write_replicates() == 1
        assert capsys.readouterr().out == "design/replicates.json exists already: it does not read as the rule's record\n"
    assert open_fds() == before


def test_a_fifo_at_the_record_path_reads_as_unreadable_and_never_blocks(monkeypatch, capsys):
    """Verifier (wave 1): `load_record` opened a FIFO at design/replicates.json and waited for a writer, under the
    store's lock, in every tick."""
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    os.mkfifo(paths.DESIGN / "replicates.json")
    unreadable_in_both(capsys)


def test_a_symlink_to_a_fifo_that_holds_a_record_reads_as_unreadable(monkeypatch, capsys, tmp_path):
    """Sibling: a symlinked FIFO whose writer has already written a record of four, and stays open. Read, it would
    give four and then wait; anything that is not a regular file reads as unreadable before any byte is read."""
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    fifo = tmp_path / "MOCK-fifo"
    os.mkfifo(fifo)
    (paths.DESIGN / "replicates.json").symlink_to(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)  # holds the FIFO open, so the writer need not wait
    writer = os.open(fifo, os.O_WRONLY)
    try:
        os.write(writer, b'{"replicates": 4}')
        unreadable_in_both(capsys)
    finally:
        os.close(writer)
        os.close(reader)


def test_a_symlink_to_a_device_reads_as_unreadable(monkeypatch, capsys):
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    (paths.DESIGN / "replicates.json").symlink_to("/dev/null")
    unreadable_in_both(capsys)


def test_a_symlink_to_a_regular_record_still_reads(monkeypatch, capsys, tmp_path):
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    target = tmp_path / "MOCK-record.json"
    target.write_bytes(b'{"replicates": 4, "decided_at": "MOCK-time"}')
    (paths.DESIGN / "replicates.json").symlink_to(target)
    before = open_fds()
    record, state, data = A.load_record()
    assert (record["replicates"], state, data) == (4, "reads", target.read_bytes())
    assert open_fds() == before


def test_a_record_that_fails_while_read_is_unreadable_and_never_raises(monkeypatch, capsys):
    """A regular file whose read fails (MOCK: the disk errs) is unreadable in both callers, and its file is closed."""
    import builtins
    import errno

    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    (paths.DESIGN / "replicates.json").write_bytes(b'{"replicates": 4}')
    real = builtins.open

    def failing(file, *args, **kwargs):
        if isinstance(file, int):
            raise OSError(errno.EIO, "MOCK read error")
        return real(file, *args, **kwargs)

    before = open_fds()
    monkeypatch.setattr(builtins, "open", failing)
    assert A.load_record() == (None, "unreadable", None)
    assert dispatch.replicates_allowed() == design.R_BASE
    monkeypatch.setattr(builtins, "open", real)
    assert capsys.readouterr().out == WAVE_3_HELD + "\n"
    assert open_fds() == before

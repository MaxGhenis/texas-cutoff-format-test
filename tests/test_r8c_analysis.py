"""Fix run 8, wave 3 (analysis-c), on MOCK tables: the replicate record is checked only on wave-1 rows that pass
the checks the rule's own gate applied before it wrote the record. Rows off their context's design, repeated rows,
a second passed attempt listed first, or a bad value in a context that drove the record leave the record
unchecked, so the run stays interim for its own reason alone. A FIFO at either public table never blocks."""

from __future__ import annotations

import os
import signal
from contextlib import contextmanager

import pytest
from mock import mock_rows
from test_r3_analysis import RUNS_ONCE, interim, run_main, settled, write_attempts
from test_r8b_analysisb import BAD_VALUE, ERCOT, UNCHECKED, shifted, wave_1_grid_r1, write_answers
from test_r8_analysis import wave_1_ready

from cutoff import analysis as A
from cutoff import dispatch, paths


def unchecked(out, text) -> None:
    rule = out["replicate_rule"]
    assert (rule["recorded"], rule["rule_now"], rule["agree"]) == (3, None, None)
    assert out["complete"] is False and UNCHECKED in text
    assert "disagrees with the rule" not in interim(text)


def test_rows_off_their_contexts_design_leave_the_record_unchecked(monkeypatch):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    moved = [{**r, "wave": 1} if r["wave"] == 2 else r for r in rows]
    write_answers(moved)
    out, text = run_main()
    unchecked(out, text)
    assert out["rows_off_design"] and interim(text).startswith("**INTERIM.** ")


def test_a_repeated_row_in_a_passed_attempt_leaves_the_record_unchecked(monkeypatch):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    twice = wave_1_grid_r1(rows)
    write_answers(rows + shifted(rows, twice, attempt=1))
    out, text = run_main()
    unchecked(out, text)
    assert out["tables"]["attempts_with_wrong_rows"] == len(twice)


def test_a_second_passed_attempt_listed_first_leaves_the_record_unchecked(monkeypatch):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows, record=3)
    twice = wave_1_grid_r1(rows)
    write_answers(rows + shifted(rows, twice, attempt=2))
    write_attempts({cid: ("passed", "passed") for cid in twice})
    lines = (paths.OUTPUTS / "attempts.csv").read_text().splitlines()
    head, body = lines[0], lines[1:]
    (paths.OUTPUTS / "attempts.csv").write_text("\n".join([head, *reversed(body)]) + "\n")  # attempt 2 listed first
    out, text = run_main()
    unchecked(out, text)
    assert interim(text) == f"**INTERIM.** 4 contexts hold more than one passed attempt. {RUNS_ONCE}"


def test_a_bad_value_in_a_context_that_drove_the_record_leaves_it_unchecked(monkeypatch):
    """The verifier's S3: a record written from tables whose shifted contexts drove it, then a NaN in one of them."""
    rows = mock_rows(sd=1.0)
    drove = wave_1_grid_r1(rows)
    rows = [r for r in rows if r["context"] not in drove] + shifted(rows, drove, attempt=1)
    recorded = A.rule_now(rows)[0]
    assert recorded != 3
    settled(monkeypatch, rows, record=recorded)
    i = next(j for j, r in enumerate(rows) if r["context"] == drove[0] and r["question"] == ERCOT)
    write_answers([{**r, "value": float("nan")} if j == i else r for j, r in enumerate(rows)])
    out, text = run_main()
    rule = out["replicate_rule"]
    assert (rule["recorded"], rule["rule_now"], rule["agree"]) == (recorded, None, None)
    assert BAD_VALUE[0].lower() + BAD_VALUE[1:] in interim(text) and "disagrees with the rule" not in interim(text)


@contextmanager
def alarm(seconds: int = 3):
    def stop(*_):
        raise TimeoutError("blocked")

    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@pytest.mark.parametrize("name", ["answers.csv", "attempts.csv"])
def test_a_fifo_at_a_public_table_never_blocks(monkeypatch, capsys, name):
    wave_1_ready(monkeypatch, sd=1.0, record=None)
    assert A.write_replicates() == 0
    capsys.readouterr()
    table = paths.OUTPUTS / name
    table.unlink()
    os.mkfifo(table)
    with alarm():
        with pytest.raises(OSError):
            A.read_tables()
        with pytest.raises(OSError):
            A.answer_table() if name == "answers.csv" else A.attempt_table()
        assert dispatch.replicates_allowed() == A.design.R_BASE
    assert capsys.readouterr().out == dispatch.WAVE_3_UNCHECKED + "\n"

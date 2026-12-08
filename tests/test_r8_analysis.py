"""Fix run 8, unit analysis: one decoder for the replicate rule's record (D1), dispatch's check that the
record agrees with the rule on wave 1's verified rows before any wave-3 context goes (D2), and answer values
and passed attempts that keep a run interim (D3). Every record here is MOCK; no test starts a command."""

from __future__ import annotations

import csv
import json
import math

import pytest
from mock import mock_reference, mock_rows
from test_analysis import in_range, public_tables, wave_1_passed, write_public
from test_r3_analysis import RUNS_ONCE, interim, run_main, settled
from test_r7_analysis import UNREAD_MD, UNREAD_WORDS

from cutoff import analysis as A
from cutoff import collect, design, dispatch, paths, store

ERCOT = "ercot_pause_lifted"
WAVE_3_HELD = "holding wave 3: design/replicates.json does not record a number of contexts a share from 3 to 6"
WAVE_3_DISAGREES = "holding wave 3: design/replicates.json disagrees with the replicate rule on wave 1's answers"
WAVE_3_UNCHECKED = ("holding wave 3: wave 1 has not finished, or its rows do not pass the replicate rule's checks, so "
                    "design/replicates.json cannot be checked against the rule")  # fmt: skip
BAD_VALUE = "1 answer row holds a value that is not a finite number in its question's registered range"
TWICE = "1 context holds more than one passed attempt"


def in_range_rows(sd: float) -> list[dict]:
    """MOCK rows at spread `sd`, each value clipped into its question's registered range, as an answer's is."""
    return in_range(mock_rows(sd=sd))


def no_constant(name):
    raise AssertionError(f"results.json holds {name}")


def results_json() -> dict:
    """outputs/results.json, read so that NaN, Infinity or -Infinity anywhere fails the test."""
    return json.loads((paths.OUTPUTS / "results.json").read_text(), parse_constant=no_constant)


# --------------------------------------------------------------- D1: one decoder for design/replicates.json

UNREADABLE = {
    "a UTF-8 byte-order mark": b'\xef\xbb\xbf{"replicates": 4}',
    "UTF-16 with its byte-order mark": '{"replicates": 4}'.encode("utf-16"),
    "UTF-16 with no byte-order mark": '{"replicates": 4}'.encode("utf-16-le"),
    "UTF-32": '{"replicates": 4}'.encode("utf-32"),
    "NaN beside the number": b'{"replicates": 4, "spread": {"MOCK": [1.0, NaN]}}',
    "Infinity deep inside": b'{"replicates": 4, "MOCK": [[{"x": Infinity}]]}',
    "-Infinity deep inside": b'{"replicates": 4, "MOCK": {"y": -Infinity}}',
    "a number too large for a float": b'{"replicates": 4, "MOCK": 1e400}',
    "NaN as the number": b'{"replicates": NaN}',
}  # fmt: skip


@pytest.mark.parametrize("body", [*UNREADABLE, "a folder"])
def test_dispatch_and_analysis_read_each_record_the_same_way(monkeypatch, capsys, body):
    """Sol r3: analysis read four from a record with a byte-order mark and from one in UTF-16 while dispatch
    held wave 3, and a folder sent analysis down its generic error path."""
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    record = paths.DESIGN / "replicates.json"
    if body == "a folder":
        record.mkdir()
    else:
        record.write_bytes(UNREADABLE[body])
    assert A.read_tables()["record_file"] == "unreadable"
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_HELD + "\n"
    out, text = run_main()
    assert out["record_file"] == "unreadable" and out["complete"] is False and out["replicate_rule"]["recorded"] is None
    assert interim(text) == f"**INTERIM.** {UNREAD_WORDS.capitalize()}. {RUNS_ONCE}"
    capsys.readouterr()
    assert A.write_replicates() == 1  # never over a file or folder that stands
    assert capsys.readouterr().out == "design/replicates.json exists already: it does not read as the rule's record\n"
    assert A.load_record()[:2] == (None, "unreadable")


@pytest.mark.parametrize("n", range(design.R_BASE, design.R_MAX + 1))
def test_a_record_in_plain_utf8_reads_in_both(monkeypatch, capsys, n):
    """The decoder dispatch uses is analysis's own: a record that reads passes on to the rule's check, where
    analysis counts it as read too."""
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    (paths.DESIGN / "replicates.json").write_bytes(b' \n{"replicates": %d, "decided_at": "MOCK-time"}\n' % n)
    record, state, data = A.load_record()
    assert (record["replicates"], state) == (n, "reads") and data == (paths.DESIGN / "replicates.json").read_bytes()
    assert A.read_tables()["record_file"] == "reads"
    dispatch.replicates_allowed()
    assert WAVE_3_HELD not in capsys.readouterr().out


def test_a_record_that_does_not_exist_is_missing_in_both(monkeypatch, capsys):
    settled(monkeypatch, mock_rows(sd=1.0), record=None)
    assert A.load_record() == (None, "missing", None)
    assert dispatch.replicates_allowed() == design.R_BASE and capsys.readouterr().out == ""


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_a_reference_with_a_non_finite_jump_stops_the_run_with_the_fixed_note(monkeypatch, constant):
    """Sibling: design/reference.json went through `json.loads` as it came, so a NaN jump reached results.json."""
    settled(monkeypatch, mock_rows(sd=1.0))
    text = json.dumps(mock_reference()).replace('"jump": 0.0', f'"jump": {constant}', 1)
    assert constant in text
    (paths.DESIGN / "reference.json").write_text(text)
    with pytest.raises(ValueError):
        A.read_tables()  # the reading itself refuses it, before any number comes from it
    with pytest.raises(ValueError):
        A.main()
    assert (paths.OUTPUTS / "results.md").read_text() == UNREAD_MD
    assert results_json()["complete"] is False


# -------------------------------------------------- D2: wave 3 waits for a record that agrees with the rule


def wave_1_ready(monkeypatch, sd: float, record: int | None):
    """Wave 1 passed in the MOCK store, the public tables whole, and the rule's record saying `record`."""
    wave_1_passed()
    rows = in_range_rows(sd)
    public_tables(monkeypatch, rows)
    write_public(rows)  # outputs/attempts.csv too, so the analysis sees wave 1 finished
    if record is not None:
        (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": record, "decided_at": "MOCK-time"}))


def wave_3_metas():
    """Every context of waves 1 and 2 passed, so only wave 3 stays due."""
    return {r["context"]: {"context": r["context"], "attempts": [{"attempt": 1, "state": "passed"}] if r["wave"] < 3 else []}
            for r in store.design_rows()}  # fmt: skip


def test_a_record_that_disagrees_with_the_rule_holds_wave_3(monkeypatch, capsys):
    """Sol r3: a plain record of four when wave 1's finished answers gave six made replicate four eligible."""
    wave_1_ready(monkeypatch, sd=20.0, record=4)
    assert A.rule_now()[0] == design.R_MAX
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_DISAGREES + "\n"
    assert {r["wave"] for r in dispatch.eligible(store.design_rows(), wave_3_metas())} == set()
    assert A.replicate_record(4, A.read_tables())["agree"] is False  # analysis applies the same check


@pytest.mark.parametrize("sd", [1.0, 10.0, 20.0])
def test_a_record_that_agrees_with_the_rule_sets_how_far_wave_3_goes(monkeypatch, capsys, sd):
    wave_1_ready(monkeypatch, sd=sd, record=None)
    rule = A.rule_now()[0]
    assert A.write_replicates() == 0
    capsys.readouterr()
    assert dispatch.replicates_allowed() == rule and capsys.readouterr().out == ""
    todo = dispatch.eligible(store.design_rows(), wave_3_metas())
    assert {r["replicate"] for r in todo} == set(range(design.R_BASE + 1, rule + 1))
    assert A.replicate_record(rule, A.read_tables())["agree"] is True


def first_wave_1(rows, value):
    """`rows` with the first wave-1 ERCOT row's value replaced by `value`."""
    i = next(i for i, r in enumerate(rows) if r["wave"] == 1 and r["question"] == ERCOT)
    return [{**r, "value": value} if j == i else r for j, r in enumerate(rows)]


def drop_wave_1_grid(rows):
    return [r for r in rows if not (r["wave"] == 1 and r["arm"] == "grid")]


SPOILED = {
    "answers that lag the store": lambda: write_public(drop_wave_1_grid(in_range_rows(20.0))),
    "a wave-1 context still awaiting its reading": lambda: store.write_meta(
        {"context": next(r["context"] for r in store.design_rows() if r["wave"] == 1), "attempts": [{"attempt": 1, "state": "review"}]}),
    "no answers table": lambda: (paths.OUTPUTS / "answers.csv").unlink(),
    "an answers table under another header": lambda: (paths.OUTPUTS / "answers.csv").write_text("MOCK\n1\n"),
    "a wave-1 value that is no number": lambda: write_public(first_wave_1(in_range_rows(20.0), "MOCK")),
    "a NaN wave-1 value": lambda: write_public(first_wave_1(in_range_rows(20.0), float("nan"))),
    "a wave-1 value past its range": lambda: write_public(first_wave_1(in_range_rows(20.0), 100.5)),
    "a field past csv's limit": lambda: write_public(first_wave_1(in_range_rows(20.0), "1" * 200_000)),
}  # fmt: skip


@pytest.mark.parametrize("spoil", SPOILED)
def test_wave_3_waits_while_wave_1_rows_do_not_pass_the_rules_checks(monkeypatch, capsys, spoil):
    """A record the rule agreed with is checked again on the rows as they stand: rows that no longer pass the
    rule's own checks cannot show agreement, so wave 3 holds, and dispatch never raises."""
    wave_1_ready(monkeypatch, sd=20.0, record=None)
    assert A.write_replicates() == 0
    capsys.readouterr()
    SPOILED[spoil]()
    assert dispatch.replicates_allowed() == design.R_BASE
    assert capsys.readouterr().out == WAVE_3_UNCHECKED + "\n"


def test_a_wave_1_context_passed_twice_in_the_store_holds_the_rule_and_wave_3(monkeypatch, capsys):
    """Sibling of D3 in the rule's own gate: two passed attempts of one wave-1 context, each with its rows,
    agree with the table but would weigh that context twice in the spreads."""
    wave_1_ready(monkeypatch, sd=20.0, record=None)
    rows = in_range_rows(20.0)
    cid = next(r["context"] for r in rows if r["wave"] == 1 and r["arm"] == "alone")
    store.write_meta({"context": cid, "attempts": [{"attempt": 1, "state": "passed"}, {"attempt": 2, "state": "passed"}]})
    write_public(rows + [{**r, "attempt": 2} for r in rows if r["context"] == cid])
    assert A.write_replicates() == 1
    assert capsys.readouterr().out == ("1 wave-1 context holds more than one passed attempt in the private store: read their "
                                       "records before the rule runs\n")  # fmt: skip
    assert not (paths.DESIGN / "replicates.json").exists()
    (paths.DESIGN / "replicates.json").write_text(json.dumps({"replicates": A.rule_now()[0], "decided_at": "MOCK-time"}))
    assert dispatch.replicates_allowed() == design.R_BASE and capsys.readouterr().out == WAVE_3_UNCHECKED + "\n"


def test_a_nan_in_wave_1_never_reaches_the_rules_record(monkeypatch, capsys):
    """Sibling: a NaN answer in wave 1 gave a NaN spread, which `json.dumps` wrote as NaN, a record no reader
    would then read. The rule now refuses, as the analysis's own check would keep the run interim."""
    wave_1_passed()
    public_tables(monkeypatch, first_wave_1(mock_rows(sd=1.0), float("nan")))
    assert A.write_replicates() == 1
    assert capsys.readouterr().out == ("outputs/answers.csv holds 1 wave-1 answer row whose value is not a finite number in its "
                                       "question's registered range: run `cutoff collect` first\n")  # fmt: skip
    assert not (paths.DESIGN / "replicates.json").exists()


# ---------------------------------------------- D3: values out of range and a context passed twice


def effect_rows():
    """MOCK answers whose alone-minus-grid ERCOT difference lies far past the margin: verdict `different`."""
    return mock_rows({"alone": {ERCOT: -12.0}}, sd=1.0)


def wave_2_ercot(rows) -> int:
    return next(i for i, r in enumerate(rows) if r["wave"] == 2 and r["arm"] == "alone" and r["question"] == ERCOT)


BAD = {
    "NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf"), "a number too large": "1e400",
    "above 100 points": 100.5, "below 0 points": -0.5,
}  # fmt: skip


@pytest.mark.parametrize("bad", BAD)
def test_a_value_that_is_not_a_finite_number_in_range_leaves_the_run_interim_and_out_of_the_numbers(monkeypatch, bad):
    """Sol r3: one wave-2 ERCOT value of NaN left complete=true, changed the verdict from `different` to
    `unresolved`, and wrote NaN into results.json."""
    rows = effect_rows()
    settled(monkeypatch, rows)
    out, _ = run_main()
    assert out["complete"] is True and out["pooled"][ERCOT]["differences"]["alone-grid"]["verdict"] == "different"
    i = wave_2_ercot(rows)
    write_public([{**r, "value": BAD[bad]} if j == i else r for j, r in enumerate(rows)])
    out, text = run_main()
    both = results_json()
    assert out["complete"] is False and both["strict"]["complete"] is False
    assert out["values_out_of_range"] == both["strict"]["values_out_of_range"] == 1
    assert interim(text) == f"**INTERIM.** {BAD_VALUE}. {RUNS_ONCE}"
    # The bad row counts for nothing: the numbers are those of the table without it.
    kept = A.analyze(A.select([r for j, r in enumerate(rows) if j != i], max_replicate=3), mock_reference())
    assert out["pooled"] == json.loads(json.dumps(kept["pooled"]))


@pytest.mark.parametrize(("question", "value"), [("senate_dem_share", 29.5), ("senate_dem_share", 70.5)])
def test_a_talarico_mean_outside_its_bounds_leaves_the_run_interim(monkeypatch, question, value):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    i = next(i for i, r in enumerate(rows) if r["wave"] == 2 and r["question"] == question)
    write_public([{**r, "value": value} if j == i else r for j, r in enumerate(rows)])
    out, text = run_main()
    assert out["complete"] is False and interim(text) == f"**INTERIM.** {BAD_VALUE}. {RUNS_ONCE}"


@pytest.mark.parametrize(("question", "value"), [(ERCOT, 0.0), (ERCOT, 100.0), ("special_session_data_centers", 100.0),
                                                 ("senate_dem_share", 30.0), ("senate_dem_share", 70.0)])  # fmt: skip
def test_a_value_at_the_edge_of_its_range_counts(monkeypatch, question, value):
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    i = next(i for i, r in enumerate(rows) if r["wave"] == 2 and r["question"] == question)
    write_public([{**r, "value": value} if j == i else r for j, r in enumerate(rows)])
    out, _ = run_main()
    assert out["complete"] is True and out["values_out_of_range"] == 0


@pytest.mark.parametrize(("value", "counts"), [(100.0 + 1e-10, True), (100.0 + 1e-6, False), (-1e-10, True), (-1e-6, False)])
def test_the_range_leaves_room_only_for_rounding(monkeypatch, value, counts):
    """`analysis.SLACK`: rounding in collect's arithmetic can never keep a run interim, and nothing larger passes."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    i = wave_2_ercot(rows)
    write_public([{**r, "value": value} if j == i else r for j, r in enumerate(rows)])
    out, _ = run_main()
    assert out["complete"] is counts and out["values_out_of_range"] == (0 if counts else 1)


def test_a_row_of_a_question_outside_the_design_is_left_to_the_table_check(monkeypatch):
    """Such a row has no registered range: the run stays interim on the table check alone, as before, and
    nothing raises."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    write_public(rows + [{**rows[wave_2_ercot(rows)], "question": "MOCK", "value": 1e6}])
    out, text = run_main()
    assert out["values_out_of_range"] == 0 and out["tables"]["attempts_with_wrong_rows"] == 1 and out["complete"] is False
    assert interim(text) == ("**INTERIM.** The answer and attempt tables disagree (1 passed attempts lack their answer rows or "
                             f"repeat one, 0 answer rows come from no passed attempt). {RUNS_ONCE}")  # fmt: skip


def pass_twice(rows, cid: str, attempt: int) -> None:
    """outputs/attempts.csv with a second passed row for `cid` (numbered `attempt`), and its answers beside it."""
    extra = [{**r, "attempt": attempt} for r in rows if r["context"] == cid] if attempt != 1 else []
    write_public(rows + extra)
    with (paths.OUTPUTS / "attempts.csv").open("a") as fh:
        csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore").writerow(
            {"context": cid, "attempt": attempt, "state": "passed"})


@pytest.mark.parametrize("attempt", [2, 1])
def test_two_passed_attempts_for_one_context_leave_the_run_interim(monkeypatch, attempt):
    """Sol r3 (the author's known case): two passed attempts for one context entered one cell as two values
    with no agreement error. Sibling: the same attempt number passed twice collapsed into one."""
    rows = mock_rows(sd=1.0)
    settled(monkeypatch, rows)
    cid = next(r["context"] for r in rows if r["wave"] == 2 and r["arm"] == "alone")
    pass_twice(rows, cid, attempt)
    out, text = run_main()
    assert out["tables"]["attempts_with_wrong_rows"] == 0 and out["tables"]["rows_without_attempt"] == 0
    assert out["complete"] is False and out["contexts_passed_twice"] == results_json()["strict"]["contexts_passed_twice"] == 1
    assert interim(text) == f"**INTERIM.** {TWICE}. {RUNS_ONCE}"


def test_results_json_never_holds_a_non_finite_number(monkeypatch):
    """Whatever the analysis computes, results.json takes no NaN: a run that would write one stops, and the
    fixed note stands in its place."""
    settled(monkeypatch, mock_rows(sd=1.0))
    real = A.analyze
    monkeypatch.setattr(A, "analyze", lambda rows, reference: {**real(rows, reference), "contexts": math.nan})
    with pytest.raises(ValueError):
        A.main()
    assert (paths.OUTPUTS / "results.md").read_text() == UNREAD_MD
    assert results_json()["complete"] is False

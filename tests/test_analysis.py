"""The registered analysis on MOCK answers made by a known process: it finds effects planted in the
answers, finds none where none were planted, and applies the bridge, Holm's method and the abstract
rule as registered."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mock import GRID_JUMP, mock_reference, mock_rows

from cutoff import analysis as A
from cutoff import collect, design, paths
from cutoff.jump import DIRECTION, KEYS, QUESTIONS, jump

ERCOT, SPECIAL = design.PRIMARY


def run(effect=None, sd=1.0, offset=0.0, seed=0, reference=None):
    return A.analyze(mock_rows(effect, sd=sd, seed=seed), reference or mock_reference(offset))


# ---------------------------------------------------------------------------------------------- holm


@settings(max_examples=300, deadline=None)
@given(st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=1, max_size=6))
def test_holm_raises_each_p_value_keeps_their_order_and_stays_a_probability(ps):
    adj = A.holm(ps)
    assert all(p <= a <= 1.0 for p, a in zip(ps, adj))
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    assert [adj[i] for i in order] == sorted(adj[i] for i in order)


def test_holm_by_hand():
    assert A.holm([0.01, 0.04]) == pytest.approx([0.02, 0.04])
    assert A.holm([0.03, 0.02]) == pytest.approx([0.04, 0.04])
    assert A.holm([0.2]) == [0.2]


# -------------------------------------------------------------------------------------- paired tests


@settings(max_examples=300, deadline=None)
@given(st.lists(st.floats(-20, 20, allow_nan=False), min_size=2, max_size=20), st.floats(0.5, 10))
def test_the_equivalence_test_passes_exactly_when_the_90_interval_lies_inside_the_margin(values, margin):
    rec = A.paired(values, margin)
    if rec["se"] == 0 or rec["se"] < 1e-9 * max(1.0, abs(rec["mean"])):
        return
    lo, hi = rec["ci90"]
    if min(abs(lo + margin), abs(hi - margin)) < 1e-9:
        return  # on the boundary
    assert (rec["p_equivalent"] < 0.05) == rec["equivalent"] == (-margin < lo and hi < margin)


def test_paired_with_fewer_than_two_values_gives_only_the_mean():
    assert A.paired([], 5.0) == {"n": 0, "mean": None}
    assert A.paired([3.0], 5.0) == {"n": 1, "mean": 3.0}


# --------------------------------------------------------------------------------------------- jumps


def test_the_grid_jump_of_cell_means_is_the_mean_of_the_contexts_jumps():
    rows = [r for r in mock_rows(sd=3.0, seed=4) if r["arm"] == "grid"]
    js = A.jumps(rows)
    by_context = {}
    for r in rows:
        by_context.setdefault((r["file"], r["family"], r["question"], r["context"]), {})[r["key"]] = r["value"]
    for (f, m, q), j in [((k[0], k[1], k[3]), v) for k, v in js.items()]:
        own = [jump([c[k] for k in KEYS]) for (ff, mm, qq, _), c in by_context.items() if (ff, mm, qq) == (f, m, q)]
        assert j == pytest.approx(np.mean(own))


def test_a_combination_with_an_empty_cell_has_no_jump():
    rows = [r for r in mock_rows() if not (r["file"] == "opus-1" and r["arm"] == "alone" and r["key"] == "dem_44.0")]
    js = A.jumps(rows)
    assert ("opus-1", "opus", "alone", ERCOT) not in js and ("opus-1", "opus", "told", ERCOT) in js


# -------------------------------------------------------------------------------------- the analysis


def test_with_no_effect_the_arms_agree_and_the_abstract_gives_the_grid_alone():
    res = run(sd=1.0)
    for q in design.PRIMARY:
        d = res["pooled"][q]["differences"]["alone-grid"]
        assert abs(d["mean"]) < 1 and d["verdict"] == "equivalent"
        assert res["pooled"][q]["families"] == list(design.FAMILIES)
    assert res["abstract"]["grid_alone_suffices"]


def test_a_planted_effect_is_found_with_its_sign_and_size():
    res = run({"alone": {ERCOT: 8.0}}, sd=1.0)
    d = res["pooled"][ERCOT]["differences"]["alone-grid"]
    assert d["mean"] == pytest.approx(8.0 * DIRECTION[ERCOT], abs=0.5)
    assert d["verdict"] == "different"
    assert res["pooled"][SPECIAL]["differences"]["alone-grid"]["verdict"] == "equivalent"
    assert res["pooled"][ERCOT]["differences"]["told-grid"]["equivalent"]
    assert res["abstract"]["gives_both_numbers"]
    assert res["abstract"]["checks"] == {f"{ERCOT}:alone-grid": False, f"{ERCOT}:told-grid": True,
                                         f"{SPECIAL}:alone-grid": True, f"{SPECIAL}:told-grid": True}  # fmt: skip


def test_an_effect_in_the_told_arm_alone_still_gives_both_numbers():
    res = run({"told": {SPECIAL: -9.0}}, sd=1.0)
    assert res["pooled"][SPECIAL]["differences"]["told-grid"]["mean"] == pytest.approx(-9.0, abs=0.5)
    assert res["abstract"]["gives_both_numbers"]


def test_the_abstract_keeps_the_alone_number_while_a_holm_verdict_is_unresolved():
    """Both alone-minus-grid intervals sit inside the margin (p = 0.04 each), but Holm doubles the
    p-values, so both verdicts read unresolved and the abstract must give both numbers."""
    rec = {"equivalent": True, "p_equivalent": 0.04, "p_equivalent_holm": 0.08, "verdict": "unresolved"}
    told = {"equivalent": True}
    pooled = {q: {"differences": {"alone-grid": dict(rec), "told-grid": dict(told)}} for q in design.PRIMARY}
    out = A.abstract_rule(pooled)
    assert out["gives_both_numbers"] and not out["grid_alone_suffices"]
    for q in design.PRIMARY:
        pooled[q]["differences"]["alone-grid"]["verdict"] = "equivalent"
    assert A.abstract_rule(pooled)["grid_alone_suffices"]
    pooled[ERCOT]["differences"]["told-grid"]["equivalent"] = False
    assert A.abstract_rule(pooled)["gives_both_numbers"]


def test_a_difference_inside_the_margin_but_not_zero_reads_equivalent():
    res = run({"alone": {ERCOT: 2.0}}, sd=0.5)
    d = res["pooled"][ERCOT]["differences"]["alone-grid"]
    assert d["p_zero_holm"] < 0.05 and d["p_equivalent_holm"] < 0.05
    assert d["verdict"] == "equivalent"


@settings(max_examples=60, deadline=None)
@given(st.floats(-12, 12), st.floats(0.2, 30), st.integers(0, 10_000))
def test_the_abstract_drops_the_alone_number_only_when_every_check_passes(effect, sd, seed):
    res = run({"alone": {ERCOT: effect}}, sd=sd, seed=seed)
    ab = res["abstract"]
    assert ab["grid_alone_suffices"] != ab["gives_both_numbers"]
    if ab["grid_alone_suffices"]:
        for q in design.PRIMARY:
            assert res["pooled"][q]["differences"]["alone-grid"]["verdict"] == "equivalent"
            lo, hi = res["pooled"][q]["differences"]["told-grid"]["ci90"]
            assert -design.MARGIN[q] < lo and hi < design.MARGIN[q]


def test_noise_too_large_to_settle_leaves_the_verdict_unresolved_and_the_abstract_gives_both():
    res = run(sd=40.0, seed=3)
    d = res["pooled"][ERCOT]["differences"]["alone-grid"]
    assert not d["equivalent"]
    assert d["verdict"] in ("unresolved", "different")
    assert res["abstract"]["gives_both_numbers"]


def test_the_bridge_holds_within_the_margin_and_fails_past_it():
    assert all(run(offset=3.0)["bridge"][m][q]["holds"] for m in design.FAMILIES for q in design.PRIMARY)
    res = run(offset=6.0)
    assert not any(res["bridge"][m][q]["holds"] for m in design.FAMILIES for q in design.PRIMARY)
    assert res["pooled"][ERCOT]["families"] == []
    assert res["pooled"][ERCOT]["differences"] == {}


def test_talaricos_share_pools_both_models_whatever_its_bridge_shows():
    res = run(offset=6.0)
    assert not any(res["bridge"][m]["senate_dem_share"]["holds"] for m in design.FAMILIES)
    assert res["pooled"]["senate_dem_share"]["families"] == list(design.FAMILIES)
    assert "verdict" not in res["pooled"]["senate_dem_share"]["differences"]["alone-grid"]


def test_a_file_without_both_jumps_for_every_pooled_model_drops_out_of_that_difference():
    rows = [r for r in mock_rows(sd=1.0) if not (r["file"] == "opus-3" and r["family"] == "sol" and r["arm"] == "alone" and r["key"] == "dem_50.5")]
    res = A.analyze(rows, mock_reference())
    assert res["pooled"][ERCOT]["differences"]["alone-grid"]["n"] == 15
    assert res["pooled"][ERCOT]["differences"]["told-grid"]["n"] == 16
    assert res["by_family"]["opus"][ERCOT]["differences"]["alone-grid"]["n"] == 16


def test_a_bridge_with_a_missing_run_does_not_hold():
    ref = mock_reference()
    ref["runs"]["sol-9"] = {"family": "sol", "questions": {q: {"jump": 0.0} for q in QUESTIONS}}
    br = A.analyze(mock_rows(sd=1.0), ref)["bridge"]
    assert not br["sol"][ERCOT]["complete"] and not br["sol"][ERCOT]["holds"]
    assert br["opus"][ERCOT]["holds"]


def test_a_primary_with_no_pooled_result_enters_holm_at_p_1():
    ref = mock_reference()
    for run_ in ref["runs"].values():
        run_["questions"][ERCOT]["jump"] -= 9.0  # every bridge fails on ERCOT alone
    res = A.analyze(mock_rows(sd=1.0), ref)
    e = res["pooled"][ERCOT]["differences"].get("alone-grid", {})
    s = res["pooled"][SPECIAL]["differences"]["alone-grid"]
    assert res["pooled"][ERCOT]["families"] == []
    assert s["p_zero_holm"] == pytest.approx(min(1.0, 2 * s["p_zero"]))
    assert s["p_equivalent_holm"] == pytest.approx(min(1.0, 2 * s["p_equivalent"]))
    assert s["verdict"] == "equivalent"
    assert not e
    report = A.report(res)
    assert f"| `{ERCOT}` | no pooled result |" in report
    assert f"| `{SPECIAL}` | no pooled result |" not in report


def test_a_family_whose_bridge_fails_drops_out_of_the_pooled_result_only():
    ref = mock_reference()
    for label, run_ in ref["runs"].items():
        if run_["family"] == "sol":
            run_["questions"][ERCOT]["jump"] -= 9.0
    res = A.analyze(mock_rows({"alone": {ERCOT: 4.0}}, sd=1.0), ref)
    assert res["pooled"][ERCOT]["families"] == ["opus"]
    assert res["by_family"]["sol"][ERCOT]["differences"]["alone-grid"]["n"] == 16


def test_the_cross_table_splits_research_from_reasoning():
    res = run(sd=0.0)
    cross = res["cross"][ERCOT]
    t = cross["jump_by_source_then_answerer"]
    for src in design.FAMILIES:
        for m in design.FAMILIES:
            assert t[src][m] == pytest.approx(GRID_JUMP[m][ERCOT])
    assert cross["research_sol_minus_opus"] == pytest.approx(0.0)
    assert cross["reasoning_sol_minus_opus"]["mean"] == pytest.approx(GRID_JUMP["sol"][ERCOT] - GRID_JUMP["opus"][ERCOT])


@settings(max_examples=50, deadline=None)
@given(st.lists(st.floats(-40, 40, allow_nan=False), min_size=24, max_size=24))
def test_with_every_jump_present_the_two_parts_add_up_to_the_gap(values):
    from cutoff import sources

    files = sorted(sources.ACCEPTED)
    js = {(f, m, "grid", ERCOT): values[2 * i + j] for i, f in enumerate(files) for j, m in enumerate(design.FAMILIES)}
    c = A.cross(js, ERCOT)
    assert c["files_missing_a_jump"] == 0
    assert c["research_sol_minus_opus"] + c["reasoning_sol_minus_opus"]["mean"] == pytest.approx(c["gap_sol_minus_opus"], abs=1e-9)


def test_a_missing_jump_withholds_the_split():
    """The review's case: a gap of 100 that a split over the remaining files would put at 104.5."""
    from cutoff import sources

    js = {}
    for f in sources.ACCEPTED:
        src = sources.family(f)
        js[(f, "opus", "grid", ERCOT)] = 0.0
        js[(f, "sol", "grid", ERCOT)] = 100.0 if src == "sol" else 0.0
    del js[("opus-1", "sol", "grid", ERCOT)]
    c = A.cross(js, ERCOT)
    assert c["files_missing_a_jump"] == 1
    assert c["research_sol_minus_opus"] is None and c["reasoning_sol_minus_opus"] is None and c["gap_sol_minus_opus"] is None
    assert c["jump_by_source_then_answerer"]["sol"]["sol"] == 100.0
    assert "no split: 1 file(s) lack a model's jump" in A.report({**run(), "cross": {**run()["cross"], ERCOT: c}})


def test_paired_against_values_worked_out_apart_from_the_code():
    """t on n - 1 degrees of freedom: with [1, 2, 3], df = 2. On df = 3 the equivalence test would pass."""
    r = A.paired([1.0, 2.0, 3.0], 3.5)
    assert r["mean"] == 2.0 and r["sd"] == 1.0 and r["se"] == pytest.approx(0.5773502692)
    assert r["p_zero"] == pytest.approx(0.0741799002, abs=1e-9)
    assert r["ci90"] == pytest.approx((0.3141455392, 3.6858544608), abs=1e-9)
    assert r["ci95"] == pytest.approx((-0.4841377118, 4.4841377118), abs=1e-9)
    assert r["p_equivalent"] == pytest.approx(0.0608449672, abs=1e-9)
    assert r["equivalent"] is False


def test_the_report_renders_in_every_case():
    for res in (run(), run({"alone": {ERCOT: 8.0}}), run(offset=9.0)):
        text = A.report(res, res)
        assert text.startswith("# The three arms on Texas: results")
        assert "not observations" in text


# ------------------------------------------------------------------------------------------ loading


def test_load_keeps_the_registered_replicates_and_strict_drops_repaired_and_read_answers(tmp_path):
    rows = mock_rows(replicates=4, labels=("opus-1",))
    rows[0]["repaired"] = "1"
    rows[1]["prior_read"] = "1"
    path = tmp_path / "answers.csv"
    with path.open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ANSWER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    assert len(A.load(path)) == len(rows)
    assert all(r["replicate"] <= 3 for r in A.load(path, max_replicate=3))
    assert len(A.load(path, strict=True)) == len(rows) - 2


def in_range(rows: list[dict]) -> list[dict]:
    """MOCK `rows` with each value clipped into its question's registered range, as every collected answer's
    is: a wide MOCK spread draws values no answer can hold, which keep a run interim on their own."""
    return [{**r, "value": min(A.RANGE[r["question"]][1], max(A.RANGE[r["question"]][0], r["value"]))} for r in rows]


def public_tables(monkeypatch, rows, states=None):
    """MOCK public tables in a temporary design/ and outputs/: the answers, the real contexts table, a
    MOCK reference, and one attempt row per context of `rows` (state `passed`, or `states[context]`)."""
    import json
    import shutil

    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    with (paths.OUTPUTS / "answers.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ANSWER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    contexts = paths.DESIGN / "contexts.csv"
    monkeypatch.setattr(paths, "DESIGN", paths.OUTPUTS)
    shutil.copyfile(contexts, paths.OUTPUTS / "contexts.csv")
    (paths.OUTPUTS / "reference.json").write_text(json.dumps(mock_reference()))
    if states is not None:
        with (paths.OUTPUTS / "attempts.csv").open("w") as fh:
            w = csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore")
            w.writeheader()
            for cid in sorted({r["context"] for r in rows}):
                w.writerow({"context": cid, "attempt": 1, "state": states.get(cid, "passed")})


def test_an_analysis_with_contexts_still_open_says_interim(monkeypatch):
    import json

    rows = mock_rows(sd=1.0)
    public_tables(monkeypatch, rows)  # no attempts table: every context reads as due
    assert A.main() == 0
    out = json.loads((paths.OUTPUTS / "results.json").read_text())["main"]
    assert out["complete"] is False and out["design"]["due"] == 1248 and out["design"]["open"] == 1248
    text = (paths.OUTPUTS / "results.md").read_text()
    assert "**INTERIM.** 1248 contexts remain open (1248 due, 0 running, 0 awaiting the reading); the replicate rule's record" in text
    assert "nothing below is a registered result" in text
    assert "The replicate rule has not run: wave 1 has not finished." in text


def test_a_complete_analysis_counts_the_design_from_the_public_tables_and_checks_the_replicate_rule(monkeypatch):
    import json

    rows = mock_rows(sd=1.0)
    stopped = next(r["context"] for r in rows if r["wave"] == 2)
    rows = [r for r in rows if r["context"] != stopped]  # a stopped context has no answer rows
    public_tables(monkeypatch, rows, {})
    with (paths.OUTPUTS / "attempts.csv").open("a") as fh:  # three failed answers stop a context
        w = csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore")
        w.writerows({"context": stopped, "attempt": k, "state": "failed"} for k in (1, 2, 3))
    # Every context at three a share has finished, but the replicate rule left no record: still interim.
    assert A.main() == 0
    both = json.loads((paths.OUTPUTS / "results.json").read_text())
    out = both["main"]
    assert out["complete"] is False and out["design"] == {"passed": 1247, "stopped": 1, "due": 0, "live": 0, "review": 0, "open": 0}
    rule = A.rule_now()[0]
    assert out["replicate_rule"] == {"used": 3, "recorded": None, "decided_at": None, "wave_1_finished": True, "rule_now": rule, "agree": False}
    assert both["strict"]["complete"] is False and both["strict"]["design"] == out["design"]  # the strict block says so too
    text = (paths.OUTPUTS / "results.md").read_text()
    assert "**INTERIM.** The replicate rule's record is missing or disagrees with the rule." in text
    assert "The design at 3 contexts a share: 1247 passed, 1 stopped, 0 open." in text
    assert f"**The replicate rule has no record, though wave 1 has finished; on its answers the rule gives {rule}.**" in text
    # With the rule's own record in place, the run is the registered one.
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": rule, "decided_at": "MOCK-time"}))
    if rule == 3:
        assert A.main() == 0
        done = json.loads((paths.OUTPUTS / "results.json").read_text())
        assert done["main"]["complete"] is True and done["strict"]["complete"] is True
        assert "INTERIM" not in (paths.OUTPUTS / "results.md").read_text()
    assert A.replicate_record(rule)["agree"] is True
    # A record edited down shows, and the run reads interim again.
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": 3 if rule != 3 else 4, "decided_at": "MOCK-time"}))
    rec = A.replicate_record(3)
    lines = "\n".join(A._standing_lines({"design": out["design"], "replicate_rule": rec, "complete": False}))
    assert rec["agree"] is False and "but wave 1's answers give" in lines and "**INTERIM.**" in lines


def test_a_finished_run_whose_record_disagrees_with_the_rule_reads_interim(monkeypatch):
    """The review's case: every base context has finished, but the record says three where wave 1's
    answers give four or more. `main` itself, not a hand-built result, must call the run interim."""
    import json

    public_tables(monkeypatch, in_range(mock_rows(sd=10.0)), {})
    rule = A.rule_now()[0]
    assert rule >= 4
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": 3, "decided_at": "MOCK-time"}))
    assert A.main() == 0
    both = json.loads((paths.OUTPUTS / "results.json").read_text())
    assert both["main"]["design"]["open"] == 0 and both["main"]["replicate_rule"]["agree"] is False
    assert both["main"]["complete"] is False and both["strict"]["complete"] is False
    text = (paths.OUTPUTS / "results.md").read_text()
    assert "**INTERIM.** The replicate rule's record is missing or disagrees with the rule." in text
    assert f"**The replicate rule's record says 3 (decided MOCK-time), but wave 1's answers give {rule}.**" in text


# ------------------------------------------------------------------- one coherent reading of the tables

LATE = tuple(f"opus-1.sol.alone.dem_50.5.r{k}" for k in (1, 2, 3))  # one cell of one file, the last to pass


def write_public(rows, live=()):
    """MOCK outputs/answers.csv from `rows`, and outputs/attempts.csv with one attempt per base context of
    the design: `submitted` for the contexts in `live`, `passed` for the rest."""
    from cutoff import store

    with (paths.OUTPUTS / "answers.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ANSWER_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with (paths.OUTPUTS / "attempts.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=collect.ATTEMPT_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in store.design_rows():
            if r["replicate"] <= design.R_BASE:
                w.writerow({"context": r["context"], "attempt": 1, "state": "submitted" if r["context"] in live else "passed"})


def late_effect_rows():
    """MOCK answers with a 4-point alone-minus-grid ERCOT difference everywhere, and a far larger one on
    the file whose last cell passes late: with that file, the difference crosses the margin."""
    rows = mock_rows({"alone": {ERCOT: -4.0}}, sd=1.0)
    for r in rows:
        if r["file"] == "opus-1" and r["family"] == "sol" and r["arm"] == "alone" and r["question"] == ERCOT:
            r["value"] -= 40.0 if r["key"] in KEYS[3:] else 0.0
    return rows


def test_a_collection_during_the_analysis_cannot_mix_two_states_into_a_final_report(monkeypatch):
    """The review's case: the final collection lands between the main and strict calculations. Before it,
    three contexts of one file still run and that file drops out of the ERCOT difference; after it, every
    context has passed. Every answer qualifies for strict, so main and strict must count the same
    contexts, and a run that saw open contexts must not call itself complete."""
    import json

    settled = late_effect_rows()
    public_tables(monkeypatch, settled)
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": 3, "decided_at": "MOCK-time"}))
    write_public([r for r in settled if r["context"] not in LATE], live=LATE)
    assert A.rule_now()[0] == 3
    real, calls = A.analyze, []

    def analyze_then_collect(rows, reference):
        out = real(rows, reference)
        if not calls:
            write_public(settled)  # the final collection
        calls.append(1)
        return out

    monkeypatch.setattr(A, "analyze", analyze_then_collect)
    assert A.main() == 0
    both = json.loads((paths.OUTPUTS / "results.json").read_text())
    assert both["main"]["contexts"] == both["strict"]["contexts"] == 1245
    assert both["main"]["complete"] is False and both["main"]["design"]["live"] == 3
    assert both["main"]["pooled"][ERCOT]["differences"]["alone-grid"]["n"] == 15
    text = (paths.OUTPUTS / "results.md").read_text()
    assert "**INTERIM.** 3 contexts remain open (0 due, 3 running, 0 awaiting the reading)." in text
    # The next run reads the settled tables whole: the registered result, with the late file counted.
    monkeypatch.setattr(A, "analyze", real)
    assert A.main() == 0
    both = json.loads((paths.OUTPUTS / "results.json").read_text())
    d = both["main"]["pooled"][ERCOT]["differences"]["alone-grid"]
    assert both["main"]["complete"] is True and d["n"] == 16 and d["verdict"] == "different"
    assert both["strict"]["pooled"][ERCOT]["differences"]["alone-grid"]["verdict"] == "different"


def test_a_passed_attempt_without_its_full_answer_rows_leaves_the_run_interim(monkeypatch):
    """Tables from two collections, or a table cut short, can show every context finished while the
    answers table lacks a passed attempt's answers or holds answers no passed attempt gave. Completion
    needs one row for each question at each of a passed attempt's keys, and no other row."""
    import json

    rows = mock_rows(sd=1.0)
    public_tables(monkeypatch, rows)
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": 3, "decided_at": "MOCK-time"}))

    def run_main():
        assert A.main() == 0
        return json.loads((paths.OUTPUTS / "results.json").read_text())["main"], (paths.OUTPUTS / "results.md").read_text()

    write_public(rows)
    out, text = run_main()
    assert out["complete"] is True
    assert out["tables"] == {"passed_attempts": 1248, "attempts_with_wrong_rows": 0, "rows_without_attempt": 0}
    # Answers from before the final collection beside attempts from after it.
    write_public([r for r in rows if r["context"] not in LATE])
    out, text = run_main()
    assert out["design"]["open"] == 0 and out["replicate_rule"]["agree"] is True
    assert out["complete"] is False and out["tables"]["attempts_with_wrong_rows"] == 3
    assert ("**INTERIM.** The answer and attempt tables disagree (3 passed attempts lack their answer rows or repeat one, "
            "0 answer rows come from no passed attempt).") in text  # fmt: skip
    # One passed grid attempt lost one row; another holds one twice.
    grid = [i for i, r in enumerate(rows) if r["arm"] == "grid"]
    write_public([r for i, r in enumerate(rows) if i != grid[0]] + [rows[grid[-1]]])
    out, _ = run_main()
    assert out["complete"] is False and out["tables"]["attempts_with_wrong_rows"] == 2
    # Answers from after the final collection beside attempts from before it.
    write_public(rows, live=LATE)
    out, _ = run_main()
    assert out["complete"] is False and out["tables"]["rows_without_attempt"] == 3 * len(QUESTIONS)


def test_collection_replaces_each_public_table_whole(monkeypatch):
    """A reader never meets a table half written: `collect` writes each through a temporary file and a
    rename."""
    from cutoff import store

    written, real = [], store.write_atomic
    monkeypatch.setattr(store, "write_atomic", lambda path, text: written.append(path.name) or real(path, text))
    monkeypatch.setattr(store, "design_rows", lambda: [])
    assert collect.write_tables() == (0, 0)
    assert sorted(written) == ["answers.csv", "attempts.csv"]


def test_the_rule_picks_the_most_replicates_when_wave_1_holds_too_few_answers(monkeypatch):
    rows = [r for r in mock_rows(sd=1.0) if not (r["family"] == "sol" and r["arm"] == "grid" and r["wave"] == 1)]
    public_tables(monkeypatch, rows)
    r, spread, why = A.rule_now()
    assert (r, spread) == (design.R_MAX, None) and "too few answers" in why


def test_the_replicate_rule_falls_due_when_wave_1_has_run_and_nothing_of_it_stays_open(monkeypatch):
    import json

    from cutoff import store

    wave1 = [r["context"] for r in store.design_rows() if r["wave"] == 1]
    put = lambda cid, *states: store.write_meta({"context": cid, "attempts": [{"attempt": i + 1, "state": x} for i, x in enumerate(states)]})  # noqa: E731
    assert A.replicates_due() is False  # nothing has run
    for cid in wave1[:-1]:
        put(cid, "passed")
    assert A.replicates_due() is False  # one context still due
    put(wave1[-1], "review")
    assert A.replicates_due() is False  # an answer awaits its reading
    put(wave1[-1], "failed", "failed", "failed")
    assert A.replicates_due() is True  # stopped counts as finished
    monkeypatch.setattr(paths, "DESIGN", paths.OUTPUTS)
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (paths.OUTPUTS / "replicates.json").write_text(json.dumps({"replicates": 3}))
    assert A.replicates_due() is False  # the rule runs once


def test_main_writes_results_from_the_store(monkeypatch):
    import json

    rows = mock_rows(sd=1.0)
    public_tables(monkeypatch, rows, {})
    assert A.main() == 0
    out = json.loads((paths.OUTPUTS / "results.json").read_text())
    assert out["main"]["pooled"][ERCOT]["differences"]["alone-grid"]["verdict"] == "equivalent"
    sent = A.registration.SENT_WITHOUT_A_LIST  # the MOCK tables list attempts, and no list stands behind them
    assert out["registration"] == {"registered": False, "stamped": False, "stamp_problems": [sent], "changed": []}
    assert "Registration: none found" in (paths.OUTPUTS / "results.md").read_text()
    assert math.isclose(out["main"]["contexts"], len({r["context"] for r in rows}))


def wave_1_passed():
    from cutoff import store

    for r in store.design_rows():
        if r["wave"] == 1:
            store.write_meta({"context": r["context"], "attempts": [{"attempt": 1, "state": "passed"}]})


def test_the_rule_refuses_a_table_that_lags_the_store_and_writes_nothing(monkeypatch, capsys):
    """A hand-run `cutoff replicates` on a stale outputs/answers.csv would otherwise fall back to six for good."""
    wave_1_passed()
    public_tables(monkeypatch, [r for r in mock_rows(sd=1.0) if not (r["wave"] == 1 and r["arm"] == "grid")])
    assert A.write_replicates() == 1 and "run `cutoff collect` first" in capsys.readouterr().out
    assert not (paths.DESIGN / "replicates.json").exists()


def test_the_rule_records_its_fallback_when_wave_1_cannot_give_a_spread(monkeypatch):
    import json

    from cutoff import store

    # Every Sol grid context of wave 1 stopped without an answer, so no spread of grid jumps exists for Sol.
    rows = [r for r in mock_rows(sd=1.0) if not (r["wave"] == 1 and r["family"] == "sol" and r["arm"] == "grid")]
    for r in store.design_rows():
        if r["wave"] == 1:
            lost = r["family"] == "sol" and r["arm"] == "grid"
            states = ["failed"] * 3 if lost else ["passed"]
            store.write_meta({"context": r["context"], "attempts": [{"attempt": i + 1, "state": x} for i, x in enumerate(states)]})
    public_tables(monkeypatch, rows)
    assert A.write_replicates() == 0
    record = json.loads((paths.DESIGN / "replicates.json").read_text())
    assert record["replicates"] == design.R_MAX and "too few answers" in record["fallback"]
    assert record["spread"] is None and record["projected_se"] is None
    assert A.write_replicates() == 1  # the rule writes once


def test_the_rule_writes_its_choice_and_its_spreads_when_wave_1_is_whole(monkeypatch):
    import json

    wave_1_passed()
    public_tables(monkeypatch, mock_rows(sd=1.0))
    assert A.write_replicates() == 0
    record = json.loads((paths.DESIGN / "replicates.json").read_text())
    assert record["replicates"] == A.rule_now()[0] and record["fallback"] is None and record["first_batch_contexts_passed"] == 156
    assert set(record["projected_se"]) == set(design.PRIMARY)

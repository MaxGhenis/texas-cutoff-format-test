"""The analysis, on MOCK answers with known jumps and against independent calculations."""

from __future__ import annotations

import json
import re
from collections import defaultdict

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from mock import API, answer, fenced, keys_of, run_study
from scipy import stats

from cutoff import analysis as A
from cutoff import batches, design, paths, registration, sources
from cutoff.jump import CELLS, DIRECTION, KEYS, QUESTIONS

REFERENCE = json.loads((paths.DESIGN / "reference.json").read_text())


def made(step, noise=0.0, seed=0, drop=()):
    """MOCK data whose signed jump is step(question, file, model, arm), plus noise on every answer."""
    rng = np.random.default_rng(seed)
    data = defaultdict(lambda: defaultdict(list))
    for q in QUESTIONS:
        for f in sources.LABELS:
            for m in design.MODELS:
                for arm in ("grid", "alone"):
                    if (f, m, arm) in drop:
                        continue
                    s = DIRECTION[q] * step(q, f, m, arm)
                    for c, k in zip(CELLS, KEYS):
                        for _ in range(2):
                            data[q, f, m, arm][k].append(40 + 0.5 * (c - 50) + (s if c > 50 else 0) + noise * rng.normal())
    return data


def gap(got, q, pair="research"):
    return got[q]["pairs"][pair]["gap"]


def test_the_analysis_recovers_known_jumps():
    size = {"grid": {"opus55": 20, "sol61": 10, "opus56": 30, "sol62": 10}, "alone": {"opus55": 12, "sol61": 8, "opus56": 29, "sol62": 13}}
    got = A.analyze(made(lambda q, f, m, a: size[a][m]), REFERENCE)
    for q in design.PRIMARY:
        want = {"research": (15, 10, -5), "current": (20, 21, 1)}
        for pair, numbers in want.items():
            assert [got[q]["pairs"][pair][k]["mean"] for k in ("grid", "alone", "gap")] == pytest.approx(numbers)
            assert gap(got, q, pair)["n"] == 16
        assert {m: round(r["gap"]["mean"], 6) for m, r in got[q]["models"].items()} == {"opus55": -8, "sol61": -2, "opus56": -1, "sol62": 3}
        assert got[q]["current minus research"]["mean"] == pytest.approx(6)


@pytest.mark.parametrize("size, noise, want", [(0, 2, "equivalent"), (-12, 2, "different"), (-2, 1, "different, by less than the margin"), (-3, 14, "unresolved")])
def test_verdicts(size, noise, want):
    for pair, models in design.PAIRS.items():  # the other pair's gap is far off, and must not matter
        got = A.analyze(made(lambda q, f, m, a: 15 + (size if m in models else 40) * (a == "alone"), noise), REFERENCE)
        assert {gap(got, q, pair)["verdict"] for q in design.PRIMARY} == {want}
        assert "verdict" not in gap(got, "senate_dem_share", pair)


def test_holm_runs_within_each_pair():
    got = A.analyze(made(lambda q, f, m, a: 10 - 1.2 * (a == "alone"), 3, seed=5), REFERENCE)
    for pair in design.PAIRS:
        for test in ("p_zero", "p_equivalence"):
            low, high = sorted(gap(got, q, pair)[test] for q in design.PRIMARY)
            assert sorted(gap(got, q, pair)[f"{test}_holm"] for q in design.PRIMARY) == pytest.approx([min(1, 2 * low), max(min(1, 2 * low), high)])


def test_the_verdict_follows_the_two_adjusted_p_values():
    low, high = 0.049, 0.05
    assert [A.verdict(a, b) for a in (low, high) for b in (low, high)] == [
        "different, by less than the margin", "different", "equivalent", "unresolved"]  # fmt: skip


@settings(max_examples=50, deadline=None)
@example([0, 0.002, 0.00400000049])
@example([4e-10] * 8 + [1.1e-9] * 8)
@given(st.lists(st.floats(-50, 50), min_size=3, max_size=16).filter(lambda x: np.std(x) > 1e-3))
def test_summaries_match_scipy(x):
    got, x = A.summarize(x, 5.0), [round(v, 9) for v in x]  # the README's rounding
    t = stats.ttest_1samp(x, 0)
    assert got["p_zero"] == pytest.approx(t.pvalue, abs=1e-9)
    assert got["ci95"] == pytest.approx(list(t.confidence_interval(0.95)))
    low = stats.ttest_1samp(x, -5, alternative="greater").pvalue
    high = stats.ttest_1samp(x, 5, alternative="less").pvalue
    assert got["p_equivalence"] == pytest.approx(max(low, high), abs=1e-9)
    inside = -5 < got["ci90"][0] and got["ci90"][1] < 5
    assert (got["p_equivalence"] < 0.05) == inside


def test_holm_by_hand():
    assert A.holm({"a": 0.01, "b": 0.04}) == {"a": 0.02, "b": 0.04}
    assert A.holm({"a": 0.03, "b": 0.02}) == {"b": 0.04, "a": 0.04}
    assert A.holm({"a": 0.8, "b": 0.9}) == {"a": 1.0, "b": 1.0}


def test_a_file_missing_an_arm_on_one_model_leaves_every_comparison_that_needs_it():
    got = A.analyze(made(lambda *a: 10, noise=1, drop={("opus-2", "sol61", "alone")}), REFERENCE)
    r = got[design.PRIMARY[0]]
    assert {p: r["pairs"][p]["gap"]["n"] for p in design.PAIRS} == {"research": 15, "current": 16}
    assert {m: r["models"][m]["gap"]["n"] for m in design.MODELS} == {"opus55": 16, "sol61": 15, "opus56": 16, "sol62": 16}
    assert r["current minus research"]["n"] == 15
    for c in (*r["pairs"].values(), *r["models"].values()):  # the table's two jumps and their gap share their files
        assert c["alone"]["n"] == c["grid"]["n"] == c["gap"]["n"]
        assert c["alone"]["mean"] - c["grid"]["mean"] == pytest.approx(c["gap"]["mean"])


def test_level_answers_and_exact_steps_leave_no_rounding_in_the_verdict():
    """Every file agrees exactly here, so only rounding could call level arms different or a 5-point gap smaller than 5."""
    flat = made(lambda *a: 0)
    for cells in flat.values():
        for k in KEYS:
            cells[k] = [10.0, 10.0]
    for (q, f, m, a), cells in flat.items():
        if a == "alone":
            for k in KEYS:
                cells[k] = [30.0, 30.0]
    got = A.analyze(flat, REFERENCE)
    d = gap(got, design.PRIMARY[0])
    assert (d["mean"], d["p_zero"], d["p_equivalence"], d["verdict"]) == (0, 1, 0, "equivalent")
    for step, want in ((5, "different"), (-5, "different"), (4.9, "different, by less than the margin"), (0, "equivalent")):
        got = A.analyze(made(lambda q, f, m, a: 10 + step * (a == "alone")), REFERENCE)
        assert {gap(got, q)["verdict"] for q in design.PRIMARY} == {want}


def test_a_spread_that_is_only_rounding_counts_as_none():
    just_inside = [5 - k * 1e-14 for k in range(16)]
    assert A.summarize(just_inside, 5.0)["p_equivalence"] == 1
    just_off_zero = [k * 1e-14 for k in range(16)]
    assert A.summarize(just_off_zero, 5.0)["p_zero"] == 1


@pytest.mark.parametrize("x", [[2e-10] * 15 + [1.46e-8], [0.005] * 15 + [0.006], [4.99] * 15 + [5.02], [-4.995] * 15 + [-5.001]])
def test_a_real_spread_is_tested_however_small(x):
    got, x = A.summarize(x, 5.0), np.round(x, 9)
    assert got["p_zero"] == pytest.approx(stats.ttest_1samp(x, 0).pvalue)
    sides = stats.ttest_1samp(x, -5, alternative="greater").pvalue, stats.ttest_1samp(x, 5, alternative="less").pvalue
    assert got["p_equivalence"] == pytest.approx(max(sides))


@pytest.mark.parametrize("gap, zero, equivalent", [(0, 1, 0), (0.1, 0, 0), (-4.9, 0, 0), (5, 0, 1), (-5, 0, 1), (5.1, 0, 1)])
def test_a_gap_that_every_file_shares_passes_inside_its_bound_and_fails_on_it(gap, zero, equivalent):
    got = A.summarize([gap] * 16, 5.0)
    assert (got["mean"], got["se"], got["p_zero"], got["p_equivalence"]) == (gap, 0, zero, equivalent)


def test_each_cell_is_the_mean_of_its_replicates():
    data = made(lambda *a: 10)
    for (q, f, m, a), cells in data.items():
        for k in KEYS[3:]:
            cells[k][1] += DIRECTION[q] * 6  # the second replicate's jump is 6 points larger
    got = A.analyze(data, REFERENCE)
    assert got[design.PRIMARY[0]]["pairs"]["research"]["alone"]["mean"] == pytest.approx(13)


def test_the_verdict_uses_holms_adjustment():
    """Each raw p-value against zero falls under 0.05, and both adjusted ones above it."""
    rng = np.random.default_rng(0)
    z = rng.normal(size=16)
    z = (z - z.mean()) / z.std(ddof=1)
    t = stats.t.ppf(1 - 0.03 / 2, 15)  # a raw p-value of 0.03
    per_file = dict(zip(sources.LABELS, 20 * (z + t / 4)))
    got = A.analyze(made(lambda q, f, m, a: 10 + per_file[f] * (a == "alone")), REFERENCE)
    for q in design.PRIMARY:
        d = gap(got, q)
        assert d["p_zero"] == pytest.approx(0.03) and d["p_zero_holm"] == pytest.approx(0.06)
        assert d["verdict"] == "unresolved"


@pytest.mark.parametrize("files, want", [(12, "equivalent"), (11, "unresolved")])
def test_fewer_than_twelve_files_get_no_verdict(files, want):
    gone = {(f, "sol61", "grid") for f in sources.LABELS[files:]}
    got = A.analyze(made(lambda *a: 10, drop=gone), REFERENCE)
    for q in design.PRIMARY:
        assert gap(got, q)["n"] == files and gap(got, q)["verdict"] == want
        assert gap(got, q, "current")["verdict"] == "equivalent"


def test_opposite_effects_cancel_in_the_pair_and_show_between_its_models():
    got = A.analyze(made(lambda q, f, m, a: 20 + {"opus55": 10, "sol61": -10}.get(m, 0) * (a == "alone")), REFERENCE)
    pair = got[design.PRIMARY[0]]["pairs"]["research"]
    assert pair["gap"]["mean"] == pytest.approx(0) and pair["gap"]["verdict"] == "equivalent"
    assert pair["second minus first"]["mean"] == pytest.approx(-20)


def test_the_readmes_precision_table():
    """Each row's standard error and its two chances, by simulation: the other question's true gap is 0, then 10."""
    rng, n, draws = np.random.default_rng(2), 16, 40_000

    def p_equivalence(se, true):
        mean = rng.normal(true, se, draws)
        seen = se * np.sqrt(rng.chisquare(n - 1, draws) / (n - 1))
        return stats.t.sf((5 - abs(mean)) / seen, n - 1)

    table = re.findall(r"^\| ([\d.]+) points \| (\d+)(?: points)? \| ([\d.]+) \| (\d+)% \| (\d+)% \|$", (paths.ROOT / "README.md").read_text(), re.M)
    assert [row[:2] for row in table] == [("5.4", "0"), ("5.4", "4"), ("8", "0")]
    for spread, between, error, *chances in table:
        se = design.planned_se(float(spread), float(between))
        assert f"{se:.2f}" == error
        for other, chance in zip((0, 10), chances):
            p, q = p_equivalence(se, 0), p_equivalence(se, other)
            low, high = np.minimum(p, q), np.maximum(p, q)
            holm = np.where(p <= q, 2 * low, np.maximum(2 * low, high))
            assert (holm < 0.05).mean() * 100 == pytest.approx(int(chance), abs=1)


def test_the_original_files_own_gap_is_reported_when_the_pooled_one_hides_it():
    """Each research model inflates by 8 points on its own six files and deflates on the other's: the pair agrees."""

    def step(q, f, m, a):
        run = REFERENCE["runs"].get(f)
        own = run and run["family"] == design.MODELS[m]["family"]
        return (run["questions"][q]["signed"] if run else 15) + (0 if a == "grid" or not run else -8 if own else 8)

    got = A.analyze(made(step), REFERENCE)
    for q in design.PRIMARY:
        assert gap(got, q)["verdict"] == "equivalent" and gap(got, q)["mean"] == pytest.approx(0)
        for m in design.PAIRS["research"]:
            d = got[q]["carry-over"][m]
            assert d["check"] == "within" and d["own files"]["gap"]["n"] == 6 and d["own files"]["gap"]["mean"] == pytest.approx(-8)


def test_the_original_files_arms_are_compared_on_the_same_files():
    """One run's file has a grid jump of 50 and no alone jump, and must not lift the mean grid jump beside the others'."""
    q, runs = design.PRIMARY[0], [f for f in sources.ACCEPTED if f.startswith("opus")]
    data = made(lambda q, f, m, a: 50 if f == runs[0] else 10 + 2 * (a == "alone"))
    del data[q, runs[0], "opus55", "alone"]
    got = A.analyze(data, REFERENCE)
    own = got[q]["carry-over"]["opus55"]["own files"]
    assert [own[k]["mean"] for k in ("grid", "alone", "gap")] == pytest.approx([10, 12, 2]) and own["gap"]["n"] == 5
    assert "  On the 5 of those files where both arms are complete: grid +10.0, alone +12.0, alone minus grid +2.0" in A.report(got, [])


def test_missing_files_are_named_with_the_gap_that_would_change_the_answer():
    data = made(lambda q, f, m, a: 10 + (20 if f in sources.LABELS[12:] else 1) * (a == "alone"))
    for f in sources.LABELS[12:]:
        data[design.PRIMARY[0], f, "sol61", "alone"]["dem_47.0"].clear()
    got = A.analyze(data, REFERENCE)
    pair = got[design.PRIMARY[0]]["pairs"]["research"]
    assert pair["gap"]["n"] == 12 and pair["gap"]["verdict"] == "different, by less than the margin"
    assert pair["lacking"] == {f: ["sol61 alone dem_47.0"] for f in sources.LABELS[12:]}
    assert pair["needed"] == pytest.approx({"-5": -23, "+0": -3, "+5": 17})  # (16 x -5 - 12 x 1) / 4, and so on
    assert got[design.PRIMARY[0]]["pairs"]["current"]["lacking"] == {} == got[design.PRIMARY[0]]["pairs"]["current"]["needed"]
    text = A.report(got, [])
    assert f"leave out {sources.LABELS[12]} (no sol61 alone dem_47.0); " in text
    assert "to be -5, those files would have to average -23.0, +0, those files" in text
    gone = A.lacking(made(lambda *a: 10, drop={("sol-1", "opus55", "grid")}), design.PRIMARY[0], design.PAIRS["research"])
    assert gone == {"sol-1": ["opus55 grid"]}


def test_a_share_with_no_answer_leaves_no_jump():
    data = made(lambda *a: 10)
    data["ercot_pause_lifted", "sol-1", "sol61", "alone"]["dem_47.0"].clear()
    jumps = A.signed_jumps(data)
    assert ("ercot_pause_lifted", "sol-1", "sol61", "alone") not in jumps and len(jumps) == 3 * 16 * 4 * 2 - 1


def test_carry_over_compares_each_runs_own_file_and_model():
    def same_as_research(q, f, m, a):
        run = REFERENCE["runs"].get(f)
        return run["questions"][q]["signed"] + 2 if run and run["family"] == design.MODELS[m]["family"] and a == "grid" else 99

    got = A.analyze(made(same_as_research), REFERENCE)
    for q in QUESTIONS:
        assert set(got[q]["carry-over"]) == set(design.PAIRS["research"])
        for m in design.PAIRS["research"]:
            d = got[q]["carry-over"][m]
            assert d["n"] == 6 and d["mean"] == pytest.approx(2) and list(d["by_file"].values()) == pytest.approx([2] * 6)
            assert d.get("check") == ("within" if q in design.PRIMARY else None)


@pytest.mark.parametrize("off, want", [(5, "within"), (-5, "within"), (5.01, "outside"), (-6, "outside"), (5.000000001, "outside")])
def test_the_carry_over_check_is_two_sided(off, want):
    j = {("ercot_pause_lifted", f, "sol61", "grid"): REFERENCE["runs"][f]["questions"]["ercot_pause_lifted"]["signed"] + off for f in sources.SOL}
    assert A.carry_over(j, "ercot_pause_lifted", "sol61", REFERENCE, 5.0)["check"] == want
    if off == 5:  # one run a billionth past the margin takes the mean past it
        j["ercot_pause_lifted", "sol-1", "sol61", "grid"] += 1e-9
        assert A.carry_over(j, "ercot_pause_lifted", "sol61", REFERENCE, 5.0)["check"] == "outside"


@pytest.mark.parametrize("nudge, want", [(0, "within"), (1e-9, "outside")])
def test_a_carry_over_mean_exactly_at_the_margin_is_within_it(nudge, want):
    """Differences of 2983/91, -2073/91 and four of 5 average exactly 5, and floats add them up to a hair more."""
    q = "special_session_data_centers"
    off = dict(zip(sources.SOL, (2983 / 91 + nudge, -2073 / 91, 5, 5, 5, 5)))
    j = {(q, f, "sol61", "grid"): REFERENCE["runs"][f]["questions"][q]["signed"] + d for f, d in off.items()}
    got = A.carry_over(j, q, "sol61", REFERENCE, 5.0)
    assert got["check"] == want and (got["mean"] == 5) == (want == "within")


def test_the_report_lists_lost_results_apart_from_attempts_with_no_reply(monkeypatch):
    run_study(monkeypatch)
    rows = batches.attempts()
    first = next(r for r in rows if r["context"] == "opus-1_opus55_grid_r1")
    early = [{**first, "state": s, "note": ""} for s in ("lost", "none", "lost")]
    monkeypatch.setattr(batches, "attempts", lambda: early + rows)
    assert "| opus55 | grid | 32 | 32 | 0 | 0 | 1 | 2 |" in A.run()


def test_small_p_values_print_as_small_and_not_as_zero():
    assert [A._p(p) for p in (0, 1e-9, 0.00049, 0.0005, 0.0304, 1)] == ["0.000", "<0.001", "<0.001", "0.001", "0.030", "1.000"]


def test_the_report_says_when_the_verdict_does_not_speak_for_the_research_runs():
    off = {"opus55": 2, "sol61": 9}

    def step(q, f, m, a):
        run = REFERENCE["runs"].get(f)
        return run["questions"][q]["signed"] + off[m] if run and m in off else 10

    data = made(step)
    text = A.report(A.analyze(data, REFERENCE), [])
    silent = "the closed prompts did not reproduce this model's research runs here, and the verdict does not speak for them."
    assert text.count(f"Outside the margin: {silent}") == 2 and text.count("Within the margin.") == 2
    assert text.count("  By file: " + ", ".join(f"{f} +9.0" for f in sources.SOL) + ".") == 2
    del data["ercot_pause_lifted", "sol-2", "sol61", "grid"]
    text = A.report(A.analyze(data, REFERENCE), [])
    assert text.count(f"Incomplete, since a run's file has no grid jump: {silent}") == 1


def test_a_missing_run_leaves_the_carry_over_check_incomplete():
    q, runs = "ercot_pause_lifted", sources.SOL[1:]
    own = {f: REFERENCE["runs"][f]["questions"][q]["signed"] for f in runs}
    got = A.carry_over({(q, f, "sol61", "grid"): own[f] for f in runs}, q, "sol61", REFERENCE, 5.0)
    assert got["check"] == "incomplete" and got["n"] == 5
    assert got["research_mean"] == pytest.approx(np.mean(list(own.values())))
    none = A.carry_over({}, q, "sol61", REFERENCE, 5.0)
    assert none["check"] == "incomplete" and none["research_mean"] is None


def test_the_whole_path_from_reply_to_report(monkeypatch):
    def p(arm):
        return lambda q, k: 0.3 + (DIRECTION[q] * (0.2 if arm == "grid" else 0.1) if KEYS.index(k) > 2 else 0)

    run_study(monkeypatch, lambda c: ("answer", fenced(answer(keys_of(c), p=p(batches.contexts()[c]["arm"])))))
    text = A.run()
    got = json.loads((paths.OUTPUTS / "results.json").read_text())["results"]
    for q in design.PRIMARY:
        for pair in design.PAIRS:
            assert [got[q]["pairs"][pair][k]["mean"] for k in ("grid", "alone")] == pytest.approx([20, 10])
            assert gap(got, q, pair)["verdict"] == "different"
    assert got["senate_dem_share"]["pairs"]["research"]["grid"]["mean"] == pytest.approx(0, abs=1e-9)
    assert text.count("| research pair | 16 | +20.0 | +10.0 | -10.0 | -10.0 to -10.0 |") == 2
    assert text.count("Verdict for the current pair: **different**") == 2
    assert text.count("gpt-6.2-sol's gap minus claude-opus-5-6's: +0.0") == 3
    assert "| opus56 | alone | 192 | 192 | 0 | 0 | 0 |" in text and (paths.OUTPUTS / "results.md").read_text() == text


def test_the_analysis_waits_for_every_context(monkeypatch):
    monkeypatch.setattr(registration, "check", lambda: None)
    with pytest.raises(A.NotReady, match="896 contexts are still open"):
        A.run()
    assert not (paths.OUTPUTS / "results.md").exists()


def test_a_context_that_failed_three_times_is_missing_and_not_blocking(monkeypatch):
    bad = "sol-3_opus55_alone_495_r1"
    run_study(monkeypatch, lambda c: ("answer", "MOCK" if c == bad else fenced(answer(keys_of(c)))))
    data = A.load()
    assert len(data["ercot_pause_lifted", "sol-3", "opus55", "alone"]["dem_49.5"]) == 1
    assert "| opus55 | alone | 192 | 191 | 1 | 3 | 0 |" in A.run()


def test_answers_that_knew_a_result_stay_in_and_the_analysis_runs_again_without_them(monkeypatch):
    knew, other = "sol-3_opus56_alone_505_r1", "sol-3_opus56_grid_r1"

    def script(c):
        return "answer", fenced(answer(keys_of(c), p=0.9 if c == knew else 0.4, notes="MOCK note" if c in (knew, other) else "none"))

    run_study(monkeypatch, script)
    assert batches.notes() == {knew: "MOCK note", other: "MOCK note"}
    with pytest.raises(A.NotReady, match="2 answers left a note"):
        A.run()
    raw = next(p for p in (paths.PRIVATE / "raw").iterdir() if "MOCK note" in p.read_text())
    kept = raw.read_text()
    for act in (lambda: raw.unlink(), lambda: raw.write_text(kept.replace("MOCK note", "none")), lambda: (paths.PRIVATE / "batches.jsonl").rename(paths.PRIVATE / "MOCK")):
        raw.write_text(kept)
        act()
        with pytest.raises(SystemExit, match="missing or has changed|not the study's own store"):
            batches.notes()
    (paths.PRIVATE / "MOCK").rename(paths.PRIVATE / "batches.jsonl")
    assert len(batches.notes()) == 2
    listed = paths.OUTPUTS / "knew_results.txt"
    listed.write_text("sol-3_opus55_grid_r1\n")
    with pytest.raises(SystemExit, match="left no note: sol-3_opus55_grid_r1"):
        A.run()
    listed.write_text(f"{knew}\n")
    text, got = A.run(), json.loads((paths.OUTPUTS / "results.json").read_text())
    q = "special_session_data_centers"
    assert got["knew_results"] == [knew]
    assert gap(got["results"], q, "current")["mean"] == pytest.approx(162 / 182 * 50 / 2 / 2 / 16)  # one of 2 replicates, 2 models, 16 files
    assert gap(got["results_without_them"], q, "current")["mean"] == pytest.approx(0)
    assert text.count("# Results") == 1 and "# The same, without the 1 answer whose note says its model knew" in text and text.count("## Answers") == 1
    listed.write_text("")
    assert "The same, without" not in A.run()


def test_the_notes_wait_until_every_context_is_closed(monkeypatch):
    monkeypatch.setattr(registration, "check", lambda: None)
    with pytest.raises(SystemExit, match="still open"):
        batches.notes()


def test_no_reply_and_a_second_failure_leave_a_context_open(monkeypatch):
    run_study(monkeypatch)
    path = paths.OUTPUTS / "attempts.csv"
    rows = path.read_text().splitlines()
    last = rows[-1].split(",")
    context, batch = last[0], last[1]
    for states in (["none"] * 4, ["failed"] * 2, ["failed", "none", "failed", "none"]):
        path.write_text("\n".join(rows[:-1] + [f"{context},{batch},{s},,,,0,0,0,0,0" for s in states]) + "\n")
        with pytest.raises(A.NotReady, match="1 contexts are still open"):
            A.load()


@pytest.mark.parametrize("states", [["passed"], ["failed"], ["none"]])
def test_nothing_follows_a_pass(monkeypatch, states):
    run_study(monkeypatch)
    path = paths.OUTPUTS / "attempts.csv"
    rows = path.read_text().splitlines()
    path.write_text("\n".join(rows + [rows[-1].replace("passed", s) for s in states]) + "\n")
    with pytest.raises(SystemExit, match="after its context closed"):
        A.load()


def test_tables_that_hold_an_impossible_answer_stop_the_analysis(monkeypatch):
    run_study(monkeypatch)
    attempts, answers = ((paths.OUTPUTS / n).read_text() for n in ("attempts.csv", "answers.csv"))
    p = next(x for x in answers.splitlines() if "ercot_pause_lifted" in x)
    q = next(x for x in answers.splitlines() if "senate_dem_share" in x)
    for old, new in ((p, p.replace("40.0,0.4", "200.0,2")), (p, p.replace("40.0,0.4", "40.0,[0.4]")), (q, q.replace("[46.0", "[56.0")), (q, q.replace("[46.0, ", "["))):
        assert old != new
        (paths.OUTPUTS / "answers.csv").write_text(answers.replace(old, new, 1))
        with pytest.raises(SystemExit, match="could not have passed"):
            A.load()
    (paths.OUTPUTS / "answers.csv").write_text(answers)
    (paths.OUTPUTS / "attempts.csv").write_text(attempts.replace("claude-opus-5-5", "MOCK", 1))
    with pytest.raises(SystemExit, match="another model"):
        A.load()


def test_the_analysis_computes_from_the_raw_answers(monkeypatch):
    run_study(monkeypatch)
    path, before = paths.OUTPUTS / "answers.csv", A.load()
    kept = path.read_text()
    path.write_text(kept.replace(",40.0,0.4", ",40.0000000001,0.4"))
    assert A.load() == before
    path.write_text(kept.replace(",40.0,0.4", ",40.00000001,0.4", 1))
    with pytest.raises(SystemExit, match="differs from its raw answer"):
        A.load()


def test_tables_that_disagree_stop_the_analysis(monkeypatch):
    run_study(monkeypatch)
    path = paths.OUTPUTS / "answers.csv"
    lines = path.read_text().splitlines(keepends=True)
    for broken in (lines[:-1], lines + lines[-1:], lines[:-1] + [lines[1]]):
        path.write_text("".join(broken))
        with pytest.raises(SystemExit, match="exactly the passed"):
            A.load()
    i = next(i for i, x in enumerate(lines) if "ercot" in x)
    path.write_text("".join(lines[:i] + [lines[i].replace(",40.0,", ",41.0,")] + lines[i + 1 :]))
    with pytest.raises(SystemExit, match="differs from its raw"):
        A.load()

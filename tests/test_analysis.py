"""The analysis, on MOCK answers with known jumps and against independent calculations."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mock import API, answer, fenced, keys_of
from scipy import stats

from cutoff import analysis as A
from cutoff import batches, design, paths, sources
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
@given(st.lists(st.floats(-50, 50), min_size=3, max_size=16).filter(lambda x: np.std(x) > 1e-3))
def test_summaries_match_scipy(x):
    got = A.summarize(x, 5.0)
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
            assert d["n"] == 6 and d["mean"] == pytest.approx(2)
            assert d.get("holds") == (True if q in design.PRIMARY else None)


def run_study(monkeypatch, script=None):
    """Fill the output tables through the MOCK provider, skipping the registration and prompt files."""
    monkeypatch.setattr(batches, "check_registration", lambda: None)
    monkeypatch.setattr(batches, "prompt_text", lambda prompt, digest: "MOCK")
    for model in design.MODELS:
        api = API(model, script)
        while batches.choose(model):
            batches.send(model, 1e6, "MOCK-org", None, api)
            batches.collect(model, api)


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
    assert "| opus56 | alone | 192 | 192 | 0 | 0 |" in text and (paths.OUTPUTS / "results.md").read_text() == text


def test_the_analysis_waits_for_every_context(monkeypatch):
    monkeypatch.setattr(batches, "check_registration", lambda: None)
    with pytest.raises(A.NotReady, match="896 contexts are still open"):
        A.run()
    assert not (paths.OUTPUTS / "results.md").exists()


def test_a_context_that_failed_three_times_is_missing_and_not_blocking(monkeypatch):
    bad = "sol-3_opus55_alone_495_r1"
    run_study(monkeypatch, lambda c: ("answer", "MOCK" if c == bad else fenced(answer(keys_of(c)))))
    data = A.load()
    assert len(data["ercot_pause_lifted", "sol-3", "opus55", "alone"]["dem_49.5"]) == 1
    assert "| opus55 | alone | 192 | 191 | 3 | 0 |" in A.run()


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

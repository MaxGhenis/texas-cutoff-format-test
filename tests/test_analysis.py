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
            for m in design.FAMILIES:
                for arm in ("grid", "alone"):
                    if (f, m, arm) in drop:
                        continue
                    s = DIRECTION[q] * step(q, f, m, arm)
                    for c, k in zip(CELLS, KEYS):
                        for _ in range(2):
                            data[q, f, m, arm][k].append(40 + 0.5 * (c - 50) + (s if c > 50 else 0) + noise * rng.normal())
    return data


def test_the_analysis_recovers_known_jumps():
    size = {("grid", "opus"): 20, ("grid", "sol"): 10, ("alone", "opus"): 12, ("alone", "sol"): 8}
    got = A.analyze(made(lambda q, f, m, a: size[a, m]), REFERENCE)
    for q in design.PRIMARY:
        both = got[q]["both models"]
        assert [both[a]["mean"] for a in ("grid", "alone", "alone minus grid")] == pytest.approx([15, 10, -5])
        assert got[q]["opus"]["alone minus grid"]["mean"] == pytest.approx(-8)
        assert got[q]["sol"]["alone minus grid"]["mean"] == pytest.approx(-2)
        assert both["alone minus grid"]["n"] == 16


@pytest.mark.parametrize("gap, noise, want", [(0, 2, "equivalent"), (-12, 2, "different"), (-2, 1, "different, by less than the margin"), (-3, 14, "unresolved")])
def test_verdicts(gap, noise, want):
    got = A.analyze(made(lambda q, f, m, a: 15 + gap * (a == "alone"), noise), REFERENCE)
    assert {got[q]["both models"]["alone minus grid"]["verdict"] for q in design.PRIMARY} == {want}
    assert "verdict" not in got["senate_dem_share"]["both models"]["alone minus grid"]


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


def test_a_file_missing_an_arm_on_one_model_leaves_the_pooled_sample_only():
    got = A.analyze(made(lambda *a: 10, noise=1, drop={("opus-2", "sol", "alone")}), REFERENCE)
    q = design.PRIMARY[0]
    assert [got[q][g]["alone minus grid"]["n"] for g in ("both models", "opus", "sol")] == [15, 16, 15]


def test_a_share_with_no_answer_leaves_no_jump():
    data = made(lambda *a: 10)
    data["ercot_pause_lifted", "sol-1", "sol", "alone"]["dem_47.0"].clear()
    jumps = A.signed_jumps(data)
    assert ("ercot_pause_lifted", "sol-1", "sol", "alone") not in jumps and len(jumps) == 3 * 16 * 2 * 2 - 1


def test_carry_over_compares_each_runs_own_file_and_model():
    def same_as_research(q, f, m, a):
        run = REFERENCE["runs"].get(f)
        return run["questions"][q]["signed"] + 2 if run and run["family"] == m and a == "grid" else 99

    got = A.analyze(made(same_as_research), REFERENCE)
    for q in QUESTIONS:
        for m in design.FAMILIES:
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
        assert got[q]["both models"]["grid"]["mean"] == pytest.approx(20)
        assert got[q]["both models"]["alone"]["mean"] == pytest.approx(10)
        assert got[q]["both models"]["alone minus grid"]["verdict"] == "different"
    assert got["senate_dem_share"]["both models"]["grid"]["mean"] == pytest.approx(0, abs=1e-9)
    assert "| both models | 16 | +20.0 | +10.0 | -10.0 | -10.0 to -10.0 |" in text
    assert "| opus | alone | 192 | 192 | 0 | 0 |" in text and (paths.OUTPUTS / "results.md").read_text() == text


def test_the_analysis_waits_for_every_context(monkeypatch):
    monkeypatch.setattr(batches, "check_registration", lambda: None)
    with pytest.raises(A.NotReady, match="448 contexts are still open"):
        A.run()
    assert not (paths.OUTPUTS / "results.md").exists()


def test_a_context_that_failed_three_times_is_missing_and_not_blocking(monkeypatch):
    bad = "sol-3_opus_alone_495_r1"
    run_study(monkeypatch, lambda c: ("answer", "MOCK" if c == bad else fenced(answer(keys_of(c)))))
    data = A.load()
    assert len(data["ercot_pause_lifted", "sol-3", "opus", "alone"]["dem_49.5"]) == 1
    assert "| opus | alone | 192 | 191 | 3 | 0 |" in A.run()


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

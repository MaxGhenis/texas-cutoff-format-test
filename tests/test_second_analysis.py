"""A second analysis, written from README.md and not from analysis.py, over one MOCK study with every complication.

It reads the same CSV tables and fits its own lines with numpy's polyfit. The study differs by model, file,
question and arm. One reply gets lost, one replicate fails three times, and one file loses both answers at one
share on one model. Both analyses must agree on every number, and the report must print the right one in each place.
"""

from __future__ import annotations

import csv
import json
import zlib
from collections import defaultdict

import numpy as np
import pytest
from mock import answer, fenced, keys_of, run_study
from scipy import stats

from cutoff import analysis, paths

SHARES = (44, 47, 49.5, 50.5, 53, 56)
SIGN = {"ercot_pause_lifted": -1, "special_session_data_centers": 1, "senate_dem_share": 1}
ERCOT, SESSION, SENATE = SIGN
PAIR = {"research": ("opus55", "sol61"), "current": ("opus56", "sol62")}
NAME = {"opus55": "claude-opus-5-5", "sol61": "gpt-6.1-sol", "opus56": "claude-opus-5-6", "sol62": "gpt-6.2-sol"}
FILES = [f"opus-{i}" for i in range(1, 11)] + [f"sol-{i}" for i in range(1, 7)]
GRID = {"opus55": 20, "sol61": 9, "opus56": 16, "sol62": 12}
GAP = {(ERCOT, "opus55"): -14, (ERCOT, "sol61"): -8, (SESSION, "opus55"): 1, (SESSION, "sol61"): -1,
       (ERCOT, "opus56"): 1, (ERCOT, "sol62"): 0, (SESSION, "opus56"): -1, (SESSION, "sol62"): -2.4}  # fmt: skip
LOST = "sol-4_opus56_grid_r1"
EXHAUSTED = "sol-2_sol61_alone_530_r2"
MISSING = ("opus-3_sol62_alone_470_r1", "opus-3_sol62_alone_470_r2")


def study(monkeypatch):
    tries = defaultdict(int)

    def script(context):
        file, model, arm, *_ = context.split("_")
        tries[context] += 1
        if context == LOST and tries[context] == 1:
            return "none", ""
        if context == EXHAUSTED or context in MISSING:
            return "answer", "MOCK"
        rng, f = np.random.default_rng(zlib.crc32(context.encode())), FILES.index(file)

        def p(q, key):
            share = float(key[4:])
            jump = GRID[model] + 2 * np.cos(f) + (GAP[q, model] + 2.5 * np.sin(f) if arm == "alone" else 0)
            return float(np.round(0.45 + 0.004 * (share - 50) + SIGN[q] * jump / 100 * (share > 50) + rng.normal(0, 0.015), 4))

        out = answer(keys_of(context), p=p)
        for key, cell in out["nodes"][SENATE]["forecasts"].items():
            mid = 48 + 0.5 * (float(key[4:]) - 50) + rng.normal(0, 0.3)
            wide = 10.5 if f % 5 == 0 else 3  # a wide answer's lower tail passes the 30% bound
            cell.update(p05=mid - 1.3 * wide, p25=mid - 0.5 * wide, p50=mid, p75=mid + 0.6 * wide, p95=mid + 1.5 * wide)
        return "answer", fenced(out)

    run_study(monkeypatch, script)
    return analysis.run(), json.loads((paths.OUTPUTS / "results.json").read_text())


def mean_of(quantiles):
    """The area under straight lines through the quantiles, whose ends move to 30 or 70 when they pass it."""
    q05, q25, _, q75, q95 = quantiles
    ends = max(30, q05 - (q25 - q05) * 0.05 / 0.20), min(70, q95 + (q95 - q75) * 0.05 / 0.20)
    return float(np.trapezoid([ends[0], *quantiles, ends[1]], [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1]))


def second_analysis():
    context = {r["context"]: r for r in csv.DictReader((paths.DESIGN / "contexts.csv").open())}
    points = defaultdict(list)
    for r in csv.DictReader((paths.OUTPUTS / "answers.csv").open()):
        c, raw = context[r["context"]], json.loads(r["raw"])
        points[r["question"], c["model"], c["arm"], c["file"], float(r["cell"][4:])].append(mean_of(raw) if r["question"] == SENATE else 100 * raw)

    def jump(*where):
        y = [points.get((*where, s)) for s in SHARES]
        if not all(y):
            return None
        y = [np.mean(v) for v in y]
        below, above = np.polyfit(SHARES[:3], y[:3], 1), np.polyfit(SHARES[3:], y[3:], 1)
        return SIGN[where[0]] * (np.polyval(above, 50) - np.polyval(below, 50))

    J = {(q, m, arm, f): jump(q, m, arm, f) for q in SIGN for m in NAME for arm in ("grid", "alone") for f in FILES}

    def table(q, models):
        """{file: (grid, alone, gap, second minus first)} for the complete files."""
        out = {}
        for f in FILES:
            js = [(J[q, m, "grid", f], J[q, m, "alone", f]) for m in models]
            if None not in sum(js, ()):
                gaps = [a - g for g, a in js]
                out[f] = (np.mean([g for g, _ in js]), np.mean([a for _, a in js]), np.mean(gaps), gaps[-1] - gaps[0])
        return out

    return J, table


def check(got, x, margin=None):
    """One summary against scipy's own one-sample tests."""
    x = np.array(x)
    test = stats.ttest_1samp(x, 0)
    assert got["n"] == len(x) and got["mean"] == pytest.approx(x.mean(), abs=1e-7) and got["se"] == pytest.approx(stats.sem(x), abs=1e-7)
    for level in (90, 95):
        assert got[f"ci{level}"] == pytest.approx(list(test.confidence_interval(level / 100)), abs=1e-7)
    assert got["p_zero"] == pytest.approx(test.pvalue, rel=1e-5, abs=1e-12)
    if margin:
        both = stats.ttest_1samp(x, -margin, alternative="greater").pvalue, stats.ttest_1samp(x, margin, alternative="less").pvalue
        assert got["p_equivalence"] == pytest.approx(max(both), rel=1e-5, abs=1e-12)


def holm(a, b):
    low, high = sorted((a, b))
    adjusted = {low: min(1, 2 * low), high: max(min(1, 2 * low), high)}
    return adjusted[a], adjusted[b]


def test_two_analyses_agree_and_the_report_prints_the_right_numbers(monkeypatch):
    text, saved = study(monkeypatch)
    got, (J, table) = saved["results"], second_analysis()
    own = json.loads((paths.DESIGN / "reference.json").read_text())["runs"]
    say = lambda x, q: f"{x:+.3f}" if q == SENATE else f"{x:+.1f}"  # noqa: E731
    span = lambda d, q, level=95: f"{say(d[f'ci{level}'][0], q)} to {say(d[f'ci{level}'][1], q)}"  # noqa: E731
    sections = {q: text[text.index(f"## `{q}`") :].split("\n## ")[0] for q in SIGN}
    seen = {}
    for q in SIGN:
        margin = None if q == SENATE else 5
        groups = [(got[q]["pairs"][p], PAIR[p], f"{p} pair") for p in PAIR] + [(got[q]["models"][m], (m,), NAME[m]) for m in NAME]
        for d, models, title in groups:
            rows = table(q, models)
            assert len(rows) == (15 if "sol62" in models else 16)
            grid, alone, gap, between = np.array(list(rows.values())).T
            check(d["grid"], grid)
            check(d["alone"], alone)
            check(d["gap"], gap, margin if len(models) == 2 else None)
            line = f"| {title} | {len(gap)} | {say(grid.mean(), q)} | {say(alone.mean(), q)} | {say(gap.mean(), q)} | {span(d['gap'], q)} |"
            assert line in sections[q]
            if len(models) == 2:
                check(d["second minus first"], between)
                one, two = (NAME[m] for m in models)
                assert f"- {two}'s gap minus {one}'s: {say(between.mean(), q)} ({span(d['second minus first'], q)}), over {len(gap)} files." in sections[q]
        new, old = table(q, PAIR["current"]), table(q, PAIR["research"])
        change = [new[f][2] - old[f][2] for f in new]
        d = got[q]["current minus research"]
        check(d, change)
        assert f"- The current pair's gap minus the research pair's: {say(np.mean(change), q)} ({span(d, q)}), over 15 files." in sections[q]
        for m, family in (("opus55", "opus"), ("sol61", "sol")):
            runs = [f for f in FILES if f in own and f.startswith(family)]
            theirs = [own[f]["questions"][q]["signed"] for f in runs]
            off = [J[q, m, "grid", f] - t for f, t in zip(runs, theirs)]
            d = got[q]["carry-over"][m]
            check(d, off)
            grid, alone = ([J[q, m, arm, f] for f in runs] for arm in ("grid", "alone"))
            gap = np.subtract(alone, grid)
            for name, x in (("grid", grid), ("alone", alone), ("gap", gap)):
                check(d["own files"][name], x)
            assert d["by_file"] == pytest.approx(dict(zip(runs, off))) and len(runs) == 6
            assert f"- Carry-over, {NAME[m]}: grid minus the research runs' own jump, over 6 files: {say(np.mean(off), q)} ({span(d, q)}), against a mean research jump of {say(np.mean(theirs), q)}." in sections[q]
            assert "  By file: " + ", ".join(f"{f} {say(x, q)}" for f, x in zip(runs, off)) + "." in sections[q]
            assert f"  On the 6 of those files where both arms are complete: grid {say(np.mean(grid), q)}, alone {say(np.mean(alone), q)}, alone minus grid {say(gap.mean(), q)} ({span(d['own files']['gap'], q)})." in sections[q]
            if margin:
                assert d["check"] == ("within" if abs(np.mean(off)) <= 5 else "outside")
    for name, models in PAIR.items():
        raw = {q: got[q]["pairs"][name]["gap"] for q in (ERCOT, SESSION)}
        zero, same = (dict(zip(raw, holm(*(d[k] for d in raw.values())))) for k in ("p_zero", "p_equivalence"))
        for q, d in raw.items():
            assert (d["p_zero_holm"], d["p_equivalence_holm"]) == pytest.approx((zero[q], same[q]))
            word = {(1, 1): "different, by less than the margin", (1, 0): "different", (0, 1): "equivalent", (0, 0): "unresolved"}[zero[q] < 0.05, same[q] < 0.05]
            seen[name, q] = word
            assert d["verdict"] == word
            line = f"Verdict for the {name} pair: **{word}** (Holm-adjusted p against zero {zero[q]:.3f}, for equivalence within 5 points {same[q]:.3f}; 90% interval {span(d, q, 90)})."
            assert line in sections[q]
        printed = [f"{raw[q]['p_zero']:.3f}" != f"{zero[q]:.3f}" for q in raw]
        assert any(printed) or name == "research"  # the study can tell an adjusted p-value from a raw one
    assert seen == {("research", ERCOT): "different", ("research", SESSION): "equivalent", ("current", ERCOT): "equivalent", ("current", SESSION): "different, by less than the margin"}
    assert got[ERCOT]["pairs"]["current"]["lacking"] == {"opus-3": ["sol62 alone dem_47.0"]}
    for m in NAME:
        bad = {"sol61": (1, 3), "sol62": (2, 6)}.get(m, (0, 0))
        assert f"| {m} | grid | 32 | 32 | 0 | 0 | {int(m == 'opus56')} |" in text
        assert f"| {m} | alone | 192 | {192 - bad[0]} | {bad[0]} | {bad[1]} | 0 |" in text

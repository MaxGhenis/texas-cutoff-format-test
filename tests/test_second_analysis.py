"""A second analysis, written from README.md and not from analysis.py, over one MOCK study with every complication.

It reads the same CSV tables and fits its own lines with numpy's polyfit. The study differs by model, file,
question and arm. One reply gets lost, one replicate fails three times, and each pair loses a different file, whose
answers at one share on one model all fail. Both analyses must agree on every number, and every line of the report
must print what this file computes. Nothing here takes a number from the analysis it checks.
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
MISSING = ("opus-3_sol62_alone_470_r1", "opus-3_sol62_alone_470_r2", "sol-5_sol61_alone_440_r1", "sol-5_sol61_alone_440_r2")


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


def sample(x, margin=None):
    """One sample's summary from scipy's own tests, once each gap is rounded to a billionth of a point."""
    x = np.array([round(float(v), 9) for v in x])
    test = stats.ttest_1samp(x, 0)
    out = {"n": len(x), "mean": x.mean(), "se": stats.sem(x), "p_zero": test.pvalue}
    out |= {f"ci{level}": list(test.confidence_interval(level / 100)) for level in (90, 95)}
    if margin:
        both = stats.ttest_1samp(x, -margin, alternative="greater").pvalue, stats.ttest_1samp(x, margin, alternative="less").pvalue
        out["p_equivalence"] = max(both)
    return out


def check(got, want):
    for k, v in want.items():
        assert got[k] == pytest.approx(v, rel=1e-5, abs=1e-9 if k != "p_zero" else 1e-12), k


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
    gaps, seen = {}, {}
    for q in SIGN:
        groups = [(got[q]["pairs"][p], PAIR[p], f"{p} pair") for p in PAIR] + [(got[q]["models"][m], (m,), NAME[m]) for m in NAME]
        for d, models, title in groups:
            rows = table(q, models)
            assert len(rows) == (15 if {"sol61", "sol62"} & set(models) else 16)
            columns = list(zip(*rows.values()))
            grid, alone = sample(columns[0]), sample(columns[1])
            gap = sample(columns[2], 5 if q != SENATE and len(models) == 2 else None)
            between = sample(columns[3]) if len(models) == 2 else None
            for k, want in (("grid", grid), ("alone", alone), ("gap", gap)):
                check(d[k], want)
            assert f"| {title} | {gap['n']} | {say(grid['mean'], q)} | {say(alone['mean'], q)} | {say(gap['mean'], q)} | {span(gap, q)} |" in sections[q]
            if between:
                gaps[title, q] = gap
                check(d["second minus first"], between)
                one, two = (NAME[m] for m in models)
                assert f"- {two}'s gap minus {one}'s: {say(between['mean'], q)} ({span(between, q)}), over {gap['n']} files." in sections[q]
        new, old = table(q, PAIR["current"]), table(q, PAIR["research"])
        change = sample([new[f][2] - old[f][2] for f in FILES if f in new and f in old])
        check(got[q]["current minus research"], change)
        assert f"- The current pair's gap minus the research pair's: {say(change['mean'], q)} ({span(change, q)}), over 14 files." in sections[q]
        for m, family in (("opus55", "opus"), ("sol61", "sol")):
            runs = [f for f in FILES if f in own and f.startswith(family)]
            theirs = [own[f]["questions"][q]["signed"] for f in runs]
            each = [J[q, m, "grid", f] - t for f, t in zip(runs, theirs)]
            whole = [f for f in runs if None not in (J[q, m, "alone", f], J[q, m, "grid", f])]
            assert len(runs) == 6 and len(whole) == (6 if m == "opus55" else 5)
            arms = {arm: [J[q, m, arm, f] for f in whole] for arm in ("grid", "alone")}
            grid, alone, gap = map(sample, (arms["grid"], arms["alone"], np.subtract(arms["alone"], arms["grid"])))
            off, d = sample(each), got[q]["carry-over"][m]
            check(d, off)
            for k, want in (("grid", grid), ("alone", alone), ("gap", gap)):
                check(d["own files"][k], want)
            assert d["by_file"] == pytest.approx(dict(zip(runs, each)))
            assert f"- Carry-over, {NAME[m]}: grid minus the research runs' own jump, over 6 files: {say(off['mean'], q)} ({span(off, q)}), against a mean research jump of {say(np.mean(theirs), q)}." in sections[q]
            assert "  By file: " + ", ".join(f"{f} {say(x, q)}" for f, x in zip(runs, each)) + "." in sections[q]
            assert f"  On the {len(whole)} of those files where both arms are complete: grid {say(grid['mean'], q)}, alone {say(alone['mean'], q)}, alone minus grid {say(gap['mean'], q)} ({span(gap, q)})." in sections[q]
            if q != SENATE:
                assert d["check"] == ("within" if abs(off["mean"]) <= 5 else "outside")
    for name in PAIR:
        raw = {q: gaps[f"{name} pair", q] for q in (ERCOT, SESSION)}
        zero, same = (dict(zip(raw, holm(*(d[k] for d in raw.values())))) for k in ("p_zero", "p_equivalence"))
        for q, d in raw.items():
            mine = got[q]["pairs"][name]["gap"]
            assert (mine["p_zero_holm"], mine["p_equivalence_holm"]) == pytest.approx((zero[q], same[q]), rel=1e-5)
            word = {(1, 1): "different, by less than the margin", (1, 0): "different", (0, 1): "equivalent", (0, 0): "unresolved"}[zero[q] < 0.05, same[q] < 0.05]
            seen[name, q] = word
            assert mine["verdict"] == word
            p, e = (f"{x:.3f}".replace("0.000", "<0.001") for x in (zero[q], same[q]))
            line = f"Verdict for the {name} pair: **{word}** (Holm-adjusted p against zero {p}, for equivalence within 5 points {e}; 90% interval {span(d, q, 90)})."
            assert line in sections[q]
        printed = [f"{raw[q]['p_zero']:.3f}" != f"{zero[q]:.3f}" for q in raw]
        assert any(printed) or name == "research"  # the study can tell an adjusted p-value from a raw one
    assert seen == {("research", ERCOT): "different", ("research", SESSION): "equivalent", ("current", ERCOT): "equivalent", ("current", SESSION): "different, by less than the margin"}
    assert [got[ERCOT]["pairs"][p]["lacking"] for p in PAIR] == [{"sol-5": ["sol61 alone dem_44.0"]}, {"opus-3": ["sol62 alone dem_47.0"]}]
    for m in NAME:
        bad = {"sol61": (3, 9), "sol62": (2, 6)}.get(m, (0, 0))
        assert f"| {m} | grid | 32 | 32 | 0 | 0 | {int(m == 'opus56')} | 0 |" in text
        assert f"| {m} | alone | 192 | {192 - bad[0]} | {bad[0]} | {bad[1]} | 0 | 0 |" in text

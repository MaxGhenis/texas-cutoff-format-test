"""The registered analysis: does asking about one share at a time change the jump at 50%?

For each file, model and arm, a jump is the registered weighted sum of the mean answers at the six shares
(`jump.py`), times the question's registered direction. The main comparison subtracts the grid arm's jump
from the alone arm's for each file and model, averages the two models, and treats the 16 files as the sample.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from . import batches, paths, sources
from .design import FAMILIES, MARGIN, MAX_FAILED, PRIMARY
from .jump import BINARY, DIRECTION, KEYS, QUESTIONS, answer_value, jump

ALPHA = 0.05


class NotReady(SystemExit):
    pass


def load() -> dict:
    """{(question, file, model, arm): {share key: [answers]}}, after checking the tables against the design."""
    design = batches.contexts()
    tried = batches.attempts()
    passed = Counter(a["context"] for a in tried if a["state"] == "passed")
    failed = Counter(a["context"] for a in tried if a["state"] == "failed")
    still = [c for c in design if not passed[c] and failed[c] < MAX_FAILED]
    if still:
        raise NotReady(f"{len(still)} contexts are still open; the analysis runs once, when none is")
    if max(passed.values(), default=0) > 1:
        raise SystemExit("a context passed twice")
    want = {
        (c, q, k)
        for c in passed
        for q in QUESTIONS
        for k in (KEYS if design[c]["cell"] == "all" else (design[c]["cell"],))
    }
    rows = batches.answers()
    if len(rows) != len(want) or {(r["context"], r["question"], r["cell"]) for r in rows} != want:
        raise SystemExit("outputs/answers.csv does not hold exactly the passed contexts' answers")
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c, value = design[r["context"]], float(r["value"])
        if not math.isclose(value, answer_value(r["question"], json.loads(r["raw"])), abs_tol=1e-9):
            raise SystemExit("a value in outputs/answers.csv differs from its raw answer")
        out[r["question"], c["file"], c["model"], c["arm"]][r["cell"]].append(value)
    return out


def signed_jumps(data: dict) -> dict:
    """{(question, file, model, arm): signed jump}, for the sets that hold an answer at all six shares."""
    return {
        key: DIRECTION[key[0]] * jump([np.mean(cells[k]) for k in KEYS])
        for key, cells in data.items()
        if all(cells.get(k) for k in KEYS)
    }


def summarize(values, margin: float | None = None) -> dict:
    """Mean, standard error, t intervals, the two-sided p-value against zero and, with a margin, the larger
    p-value of the two one-sided tests that the mean lies inside plus or minus the margin."""
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    mean, se, df = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n)), n - 1
    out = {"n": n, "mean": mean, "se": se}
    for level in (90, 95):
        half = float(stats.t.ppf(0.5 + level / 200, df)) * se
        out[f"ci{level}"] = [mean - half, mean + half]

    def above(gap):  # the one-sided p-value for a gap measured in points
        if se == 0:
            return 0.0 if gap > 0 else 1.0
        return float(stats.t.sf(gap / se, df))

    out["p_zero"] = min(1.0, 2 * above(abs(mean)))
    if margin is not None:
        out["p_equivalence"] = max(above(margin - mean), above(margin + mean))
    return out


def holm(p: dict) -> dict:
    """Holm's adjusted p-values."""
    out, floor = {}, 0.0
    for i, (k, v) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        floor = max(floor, min(1.0, (len(p) - i) * v))
        out[k] = floor
    return out


def verdict(p_zero: float, p_equivalence: float) -> str:
    different, equivalent = p_zero < ALPHA, p_equivalence < ALPHA
    if different and equivalent:
        return "different, by less than the margin"
    return "different" if different else "equivalent" if equivalent else "unresolved"


def pooled(get, files=sources.LABELS, models=FAMILIES) -> list[float]:
    """The models' mean for each file where every model has a value. `get(file, model)` may return None."""
    rows = ([get(f, m) for m in models] for f in files)
    return [float(np.mean(r)) for r in rows if all(v is not None for v in r)]


def analyze(data: dict, reference: dict) -> dict:
    j = signed_jumps(data)
    out = {}
    for q in QUESTIONS:
        margin = MARGIN if q in PRIMARY else None
        arm = lambda a: lambda f, m: j.get((q, f, m, a))  # noqa: E731

        def gap(f, m):
            a, g = j.get((q, f, m, "alone")), j.get((q, f, m, "grid"))
            return None if a is None or g is None else a - g

        groups = {"both models": FAMILIES, **{m: (m,) for m in FAMILIES}}
        out[q] = {
            name: {
                "grid": summarize(pooled(arm("grid"), models=ms)),
                "alone": summarize(pooled(arm("alone"), models=ms)),
                "alone minus grid": summarize(pooled(gap, models=ms), margin),
            }
            for name, ms in groups.items()
        }
        # The carry-over check: the closed grid against the research run whose evidence it read.
        out[q]["carry-over"] = {}
        for m in FAMILIES:
            runs = [f for f in sources.ACCEPTED if sources.family(f) == m]
            own = {f: reference["runs"][f]["questions"][q]["signed"] for f in runs}
            d = summarize([j[q, f, m, "grid"] - own[f] for f in runs if (q, f, m, "grid") in j])
            d["research_mean"] = float(np.mean(list(own.values())))
            if margin is not None:
                d["holds"] = d["n"] == len(runs) and abs(d["mean"]) <= margin
            out[q]["carry-over"][m] = d
    for test in ("p_zero", "p_equivalence"):
        adjusted = holm({q: out[q]["both models"]["alone minus grid"].get(test, 1.0) for q in PRIMARY})
        for q in PRIMARY:
            out[q]["both models"]["alone minus grid"][f"{test}_holm"] = adjusted[q]
    for q in PRIMARY:
        d = out[q]["both models"]["alone minus grid"]
        d["verdict"] = verdict(d["p_zero_holm"], d["p_equivalence_holm"])
    return out


def _f(x, digits=1) -> str:
    return "none" if x is None else f"{x:+.{digits}f}"


def _ci(d, level=95, digits=1) -> str:
    return f"{_f(d[f'ci{level}'][0], digits)} to {_f(d[f'ci{level}'][1], digits)}" if f"ci{level}" in d else "none"


def report(results: dict, counts: list[dict]) -> str:
    L = [
        "# Results",
        "",
        "Models produced every number here under stated scenarios. None is an observation. Jumps are in points, "
        "signed so that a positive jump points the registered way; Talarico's share keeps its own sign.",
        "",
    ]
    for q in QUESTIONS:
        digits = 1 if q in BINARY else 3
        L += [f"## `{q}`", "", "| | Files | Jump, grid | Jump, alone | Alone minus grid | 95% interval |", "|---|---|---|---|---|---|"]
        for name in ("both models", *FAMILIES):
            r = results[q][name]
            d = r["alone minus grid"]
            means = [_f(r[a]["mean"], digits) for a in ("grid", "alone")]
            L.append(f"| {name} | {d['n']} | {means[0]} | {means[1]} | {_f(d['mean'], digits)} | {_ci(d, 95, digits)} |")
        L.append("")
        if q in PRIMARY:
            d = results[q]["both models"]["alone minus grid"]
            L += [
                f"Verdict: **{d['verdict']}** (Holm-adjusted p against zero {d['p_zero_holm']:.3f}, "
                f"for equivalence within {MARGIN:g} points {d['p_equivalence_holm']:.3f}; 90% interval {_ci(d, 90)}).",
                "",
            ]
        for m, d in results[q]["carry-over"].items():
            held = {True: " Within the margin.", False: " Outside the margin."}.get(d.get("holds"), "")
            L.append(
                f"- {m}: grid minus the research runs' own jump, over {d['n']} files: {_f(d['mean'], digits)} "
                f"({_ci(d, 95, digits)}), against a mean research jump of {_f(d['research_mean'], digits)}.{held}"
            )
        L.append("")
    L += ["## Answers", "", "| Model | Arm | Contexts | Passed | Failed attempts | No reply |", "|---|---|---|---|---|---|"]
    L += [f"| {c['model']} | {c['arm']} | {c['contexts']} | {c['passed']} | {c['failed']} | {c['none']} |" for c in counts]
    return "\n".join(L) + "\n"


def attempt_counts() -> list[dict]:
    design, tried = batches.contexts(), batches.attempts()
    out = []
    for m in FAMILIES:
        for arm in ("grid", "alone"):
            mine = {c for c, r in design.items() if r["model"] == m and r["arm"] == arm}
            states = Counter(a["state"] for a in tried if a["context"] in mine)
            out.append({"model": m, "arm": arm, "contexts": len(mine), **{s: states[s] for s in ("passed", "failed", "none")}})
    return out


def run() -> str:
    batches.check_registration()
    results = analyze(load(), json.loads((paths.DESIGN / "reference.json").read_text()))
    counts = attempt_counts()
    text = report(results, counts)
    batches._write(paths.OUTPUTS / "results.json", json.dumps({"results": results, "answers": counts}, indent=1) + "\n")
    batches._write(paths.OUTPUTS / "results.md", text)
    return text

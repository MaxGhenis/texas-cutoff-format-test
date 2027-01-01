"""The registered analysis: does asking about one share at a time change the jump at 50%?

For each file, model and arm, a jump is the registered weighted sum of the mean answers at the six shares
(`jump.py`), times the question's registered direction. The main comparison subtracts the grid arm's jump
from the alone arm's for each file and model, averages a pair's two models, and treats the 16 files as the
sample. The research pair and the current pair each get their own verdicts.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from . import batches, paths, registration, sources
from .design import MARGIN, MAX_FAILED, MIN_FILES, MODELS, PAIRS, PRIMARY
from .jump import BINARY, DIRECTION, KEYS, QUESTIONS, answer_value, jump

ALPHA = 0.05
TINY = 1e-9  # points: a spread or a gap below this is rounding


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
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    mean, se, df = float(x.mean()), float(x.std(ddof=1) / math.sqrt(n)), n - 1
    out = {"n": n, "mean": mean, "se": se}
    for level in (90, 95):
        half = float(stats.t.ppf(0.5 + level / 200, df)) * se
        out[f"ci{level}"] = [mean - half, mean + half]

    def above(gap):  # the one-sided p-value for a gap measured in points
        if se < TINY:  # every file gives the same number
            return 0.0 if gap > TINY else 1.0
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


def by_file(j: dict, q: str, models, pick=lambda a, g: a - g) -> dict[str, float]:
    """{file: the models' mean of pick(alone jump, grid jump)}, for the files where every model has both jumps."""
    out = {}
    for f in sources.LABELS:
        pairs = [(j.get((q, f, m, "alone")), j.get((q, f, m, "grid"))) for m in models]
        if all(a is not None and g is not None for a, g in pairs):
            out[f] = float(np.mean([pick(a, g) for a, g in pairs]))
    return out


def compare(j: dict, q: str, models, margin: float | None = None) -> dict:
    """The two arms' jumps and their gap, alone minus grid, over the same files."""
    grid, alone, gap = (by_file(j, q, models, pick) for pick in (lambda a, g: g, lambda a, g: a, lambda a, g: a - g))
    out = {"grid": summarize(grid.values()), "alone": summarize(alone.values()), "gap": summarize(gap.values(), margin)}
    if len(models) == 2:  # the second model's gap minus the first's, on the same files
        one, two = ({f: d for f, d in by_file(j, q, (m,)).items() if f in gap} for m in models)
        out["second minus first"] = summarize([two[f] - one[f] for f in gap])
    return out


def carry_over(j: dict, q: str, model: str, reference: dict, margin: float | None) -> dict:
    """A research model's closed grid jump minus the jump of the research run whose evidence it read."""
    runs = [f for f in sources.ACCEPTED if sources.family(f) == MODELS[model]["family"]]
    own = {f: reference["runs"][f]["questions"][q]["signed"] for f in runs if (q, f, model, "grid") in j}
    each = {f: j[q, f, model, "grid"] - own[f] for f in own}
    out = summarize(each.values())
    out["research_mean"] = float(np.mean(list(own.values()))) if own else None
    out["by_file"] = each
    if margin is not None:
        out["check"] = "incomplete" if len(own) < len(runs) else "within" if abs(out["mean"]) <= margin + TINY else "outside"
    return out


def analyze(data: dict, reference: dict) -> dict:
    j = signed_jumps(data)
    out = {}
    for q in QUESTIONS:
        margin = MARGIN if q in PRIMARY else None
        new, old = (by_file(j, q, PAIRS[name]) for name in ("current", "research"))
        out[q] = {
            "pairs": {name: compare(j, q, models, margin) for name, models in PAIRS.items()},
            "models": {m: compare(j, q, (m,)) for m in MODELS},
            "current minus research": summarize([new[f] - old[f] for f in new if f in old]),
            "carry-over": {m: carry_over(j, q, m, reference, margin) for m in PAIRS["research"]},
        }
    for pair in PAIRS:
        gap = {q: out[q]["pairs"][pair]["gap"] for q in PRIMARY}
        for test in ("p_zero", "p_equivalence"):
            raw = {q: d[test] if d["n"] >= MIN_FILES else 1.0 for q, d in gap.items()}
            for q, p in holm(raw).items():
                gap[q][f"{test}_holm"] = p
        for d in gap.values():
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
        digits, r = 1 if q in BINARY else 3, results[q]
        L += [f"## `{q}`", "", "| | Files | Jump, grid | Jump, alone | Alone minus grid | 95% interval |", "|---|---|---|---|---|---|"]
        rows = [(f"{name} pair", r["pairs"][name]) for name in PAIRS] + [(MODELS[m]["id"], r["models"][m]) for m in MODELS]
        for name, c in rows:
            cells = [_f(c[k]["mean"], digits) for k in ("grid", "alone", "gap")]
            L.append(f"| {name} | {c['gap']['n']} | " + " | ".join(cells) + f" | {_ci(c['gap'], 95, digits)} |")
        L.append("")
        for name in PAIRS if q in PRIMARY else ():
            d = r["pairs"][name]["gap"]
            L += [
                f"Verdict for the {name} pair: **{d['verdict']}** (Holm-adjusted p against zero {d['p_zero_holm']:.3f}, "
                f"for equivalence within {MARGIN:g} points {d['p_equivalence_holm']:.3f}; 90% interval {_ci(d, 90)}).",
                "",
            ]
        for name, models in PAIRS.items():
            d, (one, two) = r["pairs"][name]["second minus first"], (MODELS[m]["id"] for m in models)
            L.append(f"- {two}'s gap minus {one}'s: {_f(d['mean'], digits)} ({_ci(d, 95, digits)}), over {d['n']} files.")
        d = r["current minus research"]
        L.append(f"- The current pair's gap minus the research pair's: {_f(d['mean'], digits)} ({_ci(d, 95, digits)}), over {d['n']} files.")
        for m, d in r["carry-over"].items():
            held = {"within": " Within the margin.", "outside": " Outside the margin.", "incomplete": " Incomplete: a run's file has no grid jump."}.get(d.get("check"), "")
            L.append(
                f"- Carry-over, {MODELS[m]['id']}: grid minus the research runs' own jump, over {d['n']} files: "
                f"{_f(d['mean'], digits)} ({_ci(d, 95, digits)}), against a mean research jump of {_f(d['research_mean'], digits)}.{held}"
            )
        L.append("")
    L += ["## Answers", "", "| Model | Arm | Contexts | Passed | Failed attempts | No reply |", "|---|---|---|---|---|---|"]
    L += [f"| {c['model']} | {c['arm']} | {c['contexts']} | {c['passed']} | {c['failed']} | {c['none']} |" for c in counts]
    return "\n".join(L) + "\n"


def attempt_counts() -> list[dict]:
    design, tried = batches.contexts(), batches.attempts()
    out = []
    for m in MODELS:
        for arm in ("grid", "alone"):
            mine = {c for c, r in design.items() if r["model"] == m and r["arm"] == arm}
            states = Counter(a["state"] for a in tried if a["context"] in mine)
            out.append({"model": m, "arm": arm, "contexts": len(mine), **{s: states[s] for s in ("passed", "failed", "none")}})
    return out


def run() -> str:
    registration.check()
    results = analyze(load(), json.loads((paths.DESIGN / "reference.json").read_text()))
    counts = attempt_counts()
    text = report(results, counts)
    batches._write(paths.OUTPUTS / "results.json", json.dumps({"results": results, "answers": counts}, indent=1) + "\n")
    batches._write(paths.OUTPUTS / "results.md", text)
    return text

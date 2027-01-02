"""The registered analysis: does asking about one share at a time change the jump at 50%?

For each file, model and arm, a jump is the registered weighted sum of the mean answers at the six shares
(`jump.py`), times the question's registered direction. The main comparison subtracts the grid arm's jump
from the alone arm's for each file and model, averages a pair's two models, and treats the 16 files as the
sample. The research pair and the current pair each get their own verdicts.

When a passed answer's note says its model knew a vote count or a result, the whole analysis runs a second
time without those answers. Somebody reads the notes first and lists them in `outputs/knew_results.txt`.
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from . import batches, paths, registration, sources
from .answer import AnswerError, checked
from .design import MARGIN, MAX_FAILED, MIN_FILES, MODELS, PAIRS, PRIMARY
from .jump import BINARY, DIRECTION, KEYS, QUESTIONS, answer_value, jump

ALPHA = 0.05
PLACES = 9  # we test gaps rounded to a billionth of a point, so that computer rounding cannot count as a gap


class NotReady(SystemExit):
    pass


def load(without=frozenset()) -> dict:
    """{(question, file, model, arm): {share key: [answers]}}, after checking the tables against the design and
    leaving out the contexts in `without`."""
    design, tried, still = batches.contexts(), batches.attempts(), batches.unclosed()
    passed = batches.contexts_of(tried, "passed")
    if still:
        raise NotReady(f"{len(still)} contexts are still open; the analysis runs once, when none is")
    closed = Counter()  # failed answers so far, or MAX_FAILED once one has passed
    for a in tried:
        c = a["context"]
        if closed[c] >= MAX_FAILED:
            raise SystemExit("outputs/attempts.csv holds an attempt after its context closed")
        if a["state"] == "passed" and not batches.served_by(a["served"], design[c]["model"]):
            raise SystemExit("outputs/attempts.csv passes an answer from another model")
        closed[c] += {"passed": MAX_FAILED, "failed": 1}.get(a["state"], 0)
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
        c = design[r["context"]]
        try:
            raw = checked(r["question"], json.loads(r["raw"]), r["context"])
        except (AnswerError, ValueError):
            raise SystemExit("outputs/answers.csv holds a raw answer that could not have passed") from None
        value = answer_value(r["question"], raw)
        if not math.isclose(float(r["value"]), value, rel_tol=0, abs_tol=1e-9):
            raise SystemExit("a value in outputs/answers.csv differs from its raw answer")
        if r["context"] in without:
            continue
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
    p-value of the two one-sided tests that the mean lies inside plus or minus the margin. When every value is the
    same there is no spread to test against: a one-sided p-value is then 0 if the mean lies on the claimed side
    of the bound, and 1 if it lies on the bound or past it."""
    x = np.round(np.asarray(list(values), dtype=float), PLACES)
    n = len(x)
    if n < 2:
        return {"n": n, "mean": float(x.mean()) if n else None}
    mean, se, df = math.fsum(x) / n, float(x.std(ddof=1) / math.sqrt(n)), n - 1
    if x.min() == x.max():
        mean, se = float(x[0]), 0.0  # exactly, since a sum can round
    out = {"n": n, "mean": mean, "se": se}
    for level in (90, 95):
        half = float(stats.t.ppf(0.5 + level / 200, df)) * se
        out[f"ci{level}"] = [mean - half, mean + half]

    def above(gap):  # the one-sided p-value for a gap measured in points
        if x.min() == x.max():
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


def by_file(j: dict, q: str, models, pick=lambda a, g: a - g) -> dict[str, float]:
    """{file: the models' mean of pick(alone jump, grid jump)}, for the files where each of these models has both jumps."""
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


def lacking(data: dict, q: str, models) -> dict[str, list[str]]:
    """{file: the answers it lacks}, for the files that a comparison of these models leaves out."""
    out = defaultdict(list)
    for f in sources.LABELS:
        for m in models:
            for arm in ("grid", "alone"):
                cells = data.get((q, f, m, arm), {})
                gone = [k for k in KEYS if not cells.get(k)]
                out[f] += [f"{m} {arm}"] if len(gone) == len(KEYS) else [f"{m} {arm} {k}" for k in gone]
    return {f: what for f, what in out.items() if what}


def needed(gap: dict, n_files: int = len(sources.LABELS)) -> dict[str, float]:
    """The mean gap the missing files would need for the mean over every file to reach zero or either margin."""
    n, rest = gap["n"], n_files - gap["n"]
    return {f"{t:+g}": (n_files * t - n * (gap["mean"] or 0.0)) / rest for t in (-MARGIN, 0.0, MARGIN)} if rest else {}


def carry_over(j: dict, q: str, model: str, reference: dict, margin: float | None) -> dict:
    """A research model's closed grid jump minus the jump of the research run whose evidence it read, and its two
    arms' jumps and their gap on those runs' files, where both arms are complete."""
    runs = [f for f in sources.ACCEPTED if sources.family(f) == MODELS[model]["family"]]
    own = {f: reference["runs"][f]["questions"][q]["signed"] for f in runs if (q, f, model, "grid") in j}
    each = {f: j[q, f, model, "grid"] - own[f] for f in own}
    out = summarize(each.values())
    out["research_mean"] = float(np.mean(list(own.values()))) if own else None
    out["by_file"] = each
    out["own files"] = compare({k: v for k, v in j.items() if k[1] in runs}, q, (model,))
    if margin is not None:
        # In whole billionths of a point, since a mean of floats can land a hair past a margin that it equals.
        total = abs(sum(round(d * 10**PLACES) for d in each.values()))
        out["check"] = "incomplete" if len(own) < len(runs) else "within" if total <= margin * 10**PLACES * len(own) else "outside"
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
        for name, models in PAIRS.items():
            out[q]["pairs"][name] |= {"lacking": lacking(data, q, models), "needed": needed(out[q]["pairs"][name]["gap"])}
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


def _p(p: float) -> str:
    return "<0.001" if 0 < p < 0.0005 else f"{p:.3f}"


def report(results: dict, counts: list[dict]) -> str:
    L = [
        "# Results",
        "",
        "Models made the forecasts, under stated scenarios, and this analysis computes every jump, interval and "
        "p-value from them. None of it is an observation of what happened. Jumps are in points, "
        "signed so that a positive jump points the registered way; Talarico's share keeps its own sign. Each interval "
        "stands alone, with no adjustment for the others.",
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
                f"Verdict for the {name} pair: **{d['verdict']}** (Holm-adjusted p against zero {_p(d['p_zero_holm'])}, "
                f"for equivalence within {MARGIN:g} points {_p(d['p_equivalence_holm'])}; 90% interval {_ci(d, 90)}).",
                "",
            ]
        for name in PAIRS:
            p = r["pairs"][name]
            if p["lacking"]:
                L.append(f"- The {name} pair's numbers leave out " + "; ".join(f"{f} (no {', '.join(w)})" for f, w in p["lacking"].items()) + ".")
            if p["lacking"] and q in PRIMARY:
                L.append("  For the mean gap over all 16 files to be " + ", ".join(f"{t}, those files would have to average {_f(x)}" for t, x in p["needed"].items()) + ".")
        for name, models in PAIRS.items():
            d, (one, two) = r["pairs"][name]["second minus first"], (MODELS[m]["id"] for m in models)
            L.append(f"- {two}'s gap minus {one}'s: {_f(d['mean'], digits)} ({_ci(d, 95, digits)}), over {d['n']} files.")
        d = r["current minus research"]
        L.append(f"- The current pair's gap minus the research pair's: {_f(d['mean'], digits)} ({_ci(d, 95, digits)}), over {d['n']} files.")
        for m, d in r["carry-over"].items():
            silent = "the closed prompts did not reproduce this model's research runs here, and the verdict does not speak for them."
            held = {
                "within": " Within the margin.",
                "outside": f" Outside the margin: {silent}",
                "incomplete": f" Incomplete, since a run's file has no grid jump: {silent}",
            }.get(d.get("check"), "")
            L.append(
                f"- Carry-over, {MODELS[m]['id']}: grid minus the research runs' own jump, over {d['n']} files: "
                f"{_f(d['mean'], digits)} ({_ci(d, 95, digits)}), against a mean research jump of {_f(d['research_mean'], digits)}.{held}"
            )
            L.append("  By file: " + (", ".join(f"{f} {_f(x, digits)}" for f, x in d["by_file"].items()) or "none") + ".")
            o = d["own files"]
            grid, alone, diff = (_f(o[k]["mean"], digits) for k in ("grid", "alone", "gap"))
            L.append(f"  On the {o['gap']['n']} of those files where both arms are complete: grid {grid}, alone {alone}, alone minus grid {diff} ({_ci(o['gap'], 95, digits)}).")
        L.append("")
    L += ["## Answers", "", "| Model | Arm | Contexts | Passed | Failed three times | Failed attempts | No reply | Result lost |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {c['model']} | {c['arm']} | {c['contexts']} | {c['passed']} | {c['contexts'] - c['passed']} | {c['failed']} | {c['none']} | {c['lost']} |" for c in counts]
    return "\n".join(L) + "\n"


def attempt_counts() -> list[dict]:
    design, tried = batches.contexts(), batches.attempts()
    out = []
    for m in MODELS:
        for arm in ("grid", "alone"):
            mine = {c for c, r in design.items() if r["model"] == m and r["arm"] == arm}
            states = Counter(a["state"] for a in tried if a["context"] in mine)
            out.append({"model": m, "arm": arm, "contexts": len(mine), **{s: states[s] for s in ("passed", "failed", "none", "lost")}})
    return out


def knew_results() -> set[str]:
    """The passed answers that a reader of the notes listed as knowing a vote count or a result."""
    noted = {a["context"] for a in batches.attempts() if a["note"] == "some"}
    path = paths.OUTPUTS / "knew_results.txt"
    if noted and not path.exists():
        raise NotReady(f"{len(noted)} answers left a note: read them with `cutoff notes`, then list in {path} those whose model knew a count or a result")
    listed = set(path.read_text().split()) if path.exists() else set()
    if not listed <= noted:
        raise SystemExit(f"{path} lists answers that left no note: {', '.join(sorted(listed - noted))}")
    return listed


def run() -> str:
    registration.check()
    reference = json.loads((paths.DESIGN / "reference.json").read_text())
    data, knew, counts = load(), knew_results(), attempt_counts()
    out = {"results": analyze(data, reference), "answers": counts, "knew_results": sorted(knew)}
    text = report(out["results"], counts)
    if knew:
        out["results_without_them"] = analyze(load(knew), reference)
        which = "1 answer whose note says its model" if len(knew) == 1 else f"{len(knew)} answers whose notes say their model"
        text += f"\n# The same, without the {which} knew a count or a result\n\n"
        text += report(out["results_without_them"], counts).split("\n## Answers", 1)[0].split("\n", 2)[2] + "\n"
    batches._write(paths.OUTPUTS / "results.json", json.dumps(out, indent=1) + "\n")
    batches._write(paths.OUTPUTS / "results.md", text)
    return text

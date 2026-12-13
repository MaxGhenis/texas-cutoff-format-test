"""The registered analysis. Every number comes from `outputs/answers.csv`, the passed contexts'
answers in points, and `design/reference.json`, the sealed runs' own jumps.

**Jumps.** For an evidence file, an answering family, an arm and a question, the cell mean is the
mean answer at a cell over that arm's contexts, and the jump is `jump.jump` of the six cell means. In
the grid arm that equals the mean of the contexts' own jumps. A signed jump is the jump times the
question's registered direction.

**Differences.** d(file, family) = signed jump in one arm minus signed jump in another. The pooled
difference of a file is the mean of d over the families that count (see the bridge). The estimate is
the mean of the files' pooled differences; its standard error is their standard deviation over the
square root of the number of files, with a t distribution on one fewer degrees of freedom. The file is
the unit: contexts within a file share its evidence.

**Tests.** For each difference: a two-sided test of zero, and an equivalence test against the
question's margin (two one-sided tests at 5%, which pass exactly when the 90% interval lies inside
plus or minus the margin). The two primary differences are alone minus grid on the ERCOT question and
on the special-session question; Holm's method adjusts their two p-values, for each kind of test. A
primary question with no pooled result enters Holm's adjustment with a p-value of 1.

**Bridge.** For each family and question: the mean, over that family's accepted sealed runs, of the
closed grid jump from the run's own evidence file, answered by the same family, minus the run's sealed
jump. The bridge holds when that mean lies within the margin. A family whose bridge fails on a
primary question drops out of that question's pooled differences; with no family left, the question
has no pooled result. Talarico's share, which takes no verdict, pools both families whatever its
bridge shows.

**What a paper's abstract reports** (`abstract_rule`): the research runs' jumps alone if both primary
verdicts read equivalent and, on both primary questions, the unadjusted 90% interval of told minus
grid lies inside the margin; otherwise those jumps beside the alone arm's pooled jumps from this test.

**When it runs.** The registered analysis runs once, when no context of the design stays due, live or
in review (`design_counts`, from the public tables), each table's header is its registered columns
(`collect.ANSWER_COLUMNS`, `collect.ATTEMPT_COLUMNS`) and every row holds exactly those columns
(`read_table`), the answers table holds exactly the answers of the attempts the attempts table marks
passed (`table_agreement`), every answer row carries its context's columns of `design/contexts.csv`
(`rows_off_design`) and a finite value in its question's registered range (`in_range`; a row that does
not counts for nothing), no context holds more than one passed attempt (`passed_twice`), and the
replicate rule's record exists, still agrees with the rule on wave 1's rows, which pass the checks the rule's
gate applied before it wrote the record (`replicate_record`, `checked_rows`; rows that fail one leave the
record unchecked, and that check names why the run is interim), and gives the number of contexts a share the
analysis counts. A `design/replicates.json` that is not UTF-8 with no byte-order
mark, does not read as JSON with no NaN or infinity at any depth, or holds no integer "replicates" from 3
to 6, or anything there that is not a regular file, counts as a missing record (`read_record`,
`load_record`, which dispatch uses too). `main` reads each file once (`read_tables`), takes every
number from that reading, and hands the registration check the SHA-256 of the bytes it read, so the
report on the registration describes the same bytes. It labels any other run INTERIM and names each
condition that failed, so a skipped rule, an edited record, a table cut inside a row, a table under
another header or tables from two collections cannot yield a registered result. A run that raises
first replaces `outputs/results.md` and `outputs/results.json` with a short INTERIM note in fixed
words, so no earlier result stands beside a run that could not read its inputs. `results.json` never
holds NaN or an infinity: a run that would write one raises. `design/reference.json` with NaN or an
infinity at any depth does not read.

**The rule's own gate.** `write_replicates` writes its one-time record only when wave 1's rows pass the
checks the analysis applies (`wave_1_gate`): both tables carry their registered headers and whole rows,
and the answers table holds exactly the answers of wave 1's passed attempts in the private store, each
under its context's design columns and with a finite value in its question's registered range, with no
other wave-1 row and no wave-1 context passed twice. Dispatch sends wave 3 only while that gate passes and
the rule on those rows gives the record's number (`dispatch.replicates_allowed`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import stat
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

from . import collect, design, paths, registration, sources, store
from .jump import BINARY, DIRECTION, KEYS, QUANTITY, QUESTIONS, SCALE, SENATE_BOUNDS, jump

ARMS = ("grid", "alone", "told")
CONTRASTS = (("alone", "grid"), ("told", "grid"), ("told", "alone"))
PRIMARY_CONTRAST = ("alone", "grid")
ALPHA = 0.05


def _rows(n: int, what: str = "row") -> str:
    return f"{n} {what}{'' if n == 1 else 's'}"


def _text(data: bytes) -> io.TextIOWrapper:
    """Bytes already read, as `open` gives a file's text."""
    return io.TextIOWrapper(io.BytesIO(data))


def _no_constant(name: str):
    raise ValueError(f"{name} is not JSON")


def _finite(text: str) -> float:
    x = float(text)
    if not math.isfinite(x):
        raise ValueError("a number too large for a float")
    return x


def decode_json(data: bytes | str):
    """JSON as `json.loads` reads it, except that NaN, Infinity and -Infinity, and a number too large for a
    float, raise ValueError wherever they stand. The analysis reads design/reference.json and the replicate
    rule's record this way."""
    return json.loads(data, parse_constant=_no_constant, parse_float=_finite)


# The registered range of an answer in points: a probability from 0 to 1, times 100, or the mean of a
# Talarico distribution, whose quantiles and tails keep within SENATE_BOUNDS. SLACK leaves room for rounding
# in collect's arithmetic, far below the precision of any answer.
RANGE = {**{q: (0.0, SCALE[q]) for q in BINARY}, **{q: SENATE_BOUNDS for q in QUANTITY}}
SLACK = 1e-9


def in_range(row: dict) -> bool:
    """Whether an answer row's value is a finite number in its question's registered range (`RANGE`).
    NaN fails both comparisons; an infinity fails one. A row of a question outside the design has no range
    and passes here; `table_agreement` counts it."""
    bounds = RANGE.get(row["question"])
    return bounds is None or bounds[0] - SLACK <= row["value"] <= bounds[1] + SLACK


def passed_twice(attempts: dict) -> int:
    """How many contexts of `attempts` ({context: [{attempt, state}]}) hold more than one passed attempt."""
    return sum(sum(a["state"] == "passed" for a in atts) > 1 for atts in attempts.values())


def read_table(data: bytes, columns) -> tuple[list[dict], int, bool]:
    """A public table from its bytes: the rows that hold exactly its columns, how many rows do not, and
    whether its header is `columns`, its registered columns. `csv.DictReader` fills a short row's
    missing columns with None and keeps a long row's extra fields under the key None, so a table cut
    inside a row would otherwise read as whole, with that row's last value cut. Under any other header
    no column can be trusted to hold what its name says, so no row of it counts as whole."""
    reader = csv.DictReader(_text(data))
    rows = list(reader)
    if reader.fieldnames != list(columns):
        return [], len(rows), False
    whole = [r for r in rows if None not in r and None not in r.values()]
    return whole, len(rows) - len(whole), True


def regular_bytes(path: Path) -> bytes:
    """The bytes of the regular file at `path`, opened without waiting for a FIFO's writer. A missing file raises
    `FileNotFoundError`; anything else there that is not a regular file (a folder, a FIFO, a device) raises
    `OSError` before any byte is read, so no reading of a public table ever blocks."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(f"{Path(path).name} is not a regular file")
        with open(fd, "rb", closefd=False) as fh:
            return fh.read()
    finally:
        os.close(fd)


def answer_table(path=None, data: bytes | None = None) -> tuple[list[dict], int, bool]:
    """Every whole row of `outputs/answers.csv` (or of `data`, its bytes already read), its numbers read;
    how many rows are not whole; and whether its header is `collect.ANSWER_COLUMNS`."""
    if data is None:
        data = regular_bytes(Path(path or paths.OUTPUTS / "answers.csv"))
    rows, cut, header = read_table(data, collect.ANSWER_COLUMNS)
    for r in rows:
        r["replicate"], r["wave"], r["value"] = int(r["replicate"]), int(r["wave"]), float(r["value"])
    return rows, cut, header


def load(path=None, max_replicate: int | None = None, strict: bool = False, wave: int | None = None) -> list[dict]:
    """The answer rows that count: replicates up to `max_replicate`; with `strict`, no repaired answer
    and none whose prior_context needed the reading. It refuses a table under another header or one
    that holds a cut row."""
    rows, cut, header = answer_table(path)
    if not header:
        raise ValueError(f"the header of {path or 'outputs/answers.csv'} differs from its registered columns")
    if cut:
        raise ValueError(f"{path or 'outputs/answers.csv'} holds {_rows(cut)} with a missing or extra column")
    return select(rows, max_replicate, strict, wave)


def select(rows: list[dict], max_replicate: int | None = None, strict: bool = False, wave: int | None = None) -> list[dict]:
    """The rows of `load` that count, as `load` picks them, from rows already read."""
    out = []
    for r in rows:
        if max_replicate is not None and r["replicate"] > max_replicate:
            continue
        if wave is not None and r["wave"] != wave:
            continue
        if strict and (r["repaired"] == "1" or r["prior_read"] == "1"):
            continue
        out.append(r)
    return out


def cell_values(rows: list[dict]) -> dict:
    """{(file, family, arm, question): {key: [each context's answer]}}."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[(r["file"], r["family"], r["arm"], r["question"])][r["key"]].append(r["value"])
    return out


def jumps(rows: list[dict]) -> dict:
    """{(file, family, arm, question): the jump of the six cell means}; a combination with an empty
    cell has no jump and is left out."""
    out = {}
    for combo, cells in cell_values(rows).items():
        if all(cells.get(k) for k in KEYS):
            out[combo] = jump([float(np.mean(cells[k])) for k in KEYS])
    return out


def interval(values, level: float) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    n = len(v)
    half = stats.t.ppf(0.5 + level / 2, n - 1) * v.std(ddof=1) / math.sqrt(n)
    return float(v.mean() - half), float(v.mean() + half)


def paired(values, margin: float | None = None) -> dict:
    """The mean of per-file values with its t-based intervals and tests."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return {"n": n, "mean": float(v.mean()) if n else None}
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    se = sd / math.sqrt(n)
    out = {"n": n, "mean": mean, "sd": sd, "se": se, "ci90": interval(v, 0.90), "ci95": interval(v, 0.95)}
    if se == 0:
        out["p_zero"] = 1.0 if mean == 0 else 0.0
        if margin is not None:
            out.update(margin=margin, p_equivalent=0.0 if abs(mean) < margin else 1.0, equivalent=abs(mean) < margin)
        return out
    out["p_zero"] = float(2 * stats.t.sf(abs(mean) / se, n - 1))
    if margin is not None:
        p_low = float(stats.t.sf((mean + margin) / se, n - 1))  # against: the mean lies at or below -margin
        p_high = float(stats.t.cdf((mean - margin) / se, n - 1))  # against: the mean lies at or above +margin
        out.update(margin=margin, p_equivalent=max(p_low, p_high))
        out["equivalent"] = -margin < out["ci90"][0] and out["ci90"][1] < margin
    return out


def holm(ps: list[float]) -> list[float]:
    """Holm's step-down adjusted p-values, in the order given."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adjusted, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = running
    return adjusted


def signed_jumps(js: dict) -> dict:
    return {k: v * DIRECTION[k[3]] for k, v in js.items()}


def bridge(js: dict, reference: dict) -> dict:
    """{family: {question: {mean, ci90, holds, files}}}: closed grid jump minus sealed jump, over the
    family's accepted runs."""
    out: dict = {}
    for fam in design.FAMILIES:
        out[fam] = {}
        for q in QUESTIONS:
            files = {}
            for label, run in reference["runs"].items():
                if run["family"] == fam and (label, fam, "grid", q) in js:
                    closed, sealed = js[(label, fam, "grid", q)], run["questions"][q]["jump"]
                    files[label] = {"closed": closed, "sealed": sealed, "difference": closed - sealed}
            rec = paired([f["difference"] for f in files.values()], design.MARGIN[q])
            expected = sum(run["family"] == fam for run in reference["runs"].values())
            rec["complete"] = len(files) == expected
            rec["holds"] = bool(rec["complete"] and rec.get("mean") is not None and abs(rec["mean"]) <= design.MARGIN[q])
            rec["files"] = files
            out[fam][q] = rec
    return out


def file_differences(sj: dict, q: str, hi: str, lo: str, families) -> dict[str, float]:
    """{file: the mean over `families` of signed jump in arm `hi` minus arm `lo`}, for the files where
    every family in `families` has both jumps."""
    out = {}
    for f in sources.LABELS:
        ds = [sj[(f, m, hi, q)] - sj[(f, m, lo, q)] for m in families if (f, m, hi, q) in sj and (f, m, lo, q) in sj]
        if families and len(ds) == len(families):
            out[f] = float(np.mean(ds))
    return out


def arm_levels(sj: dict, q: str, arm: str, families) -> dict[str, float]:
    out = {}
    for f in sources.LABELS:
        vs = [sj[(f, m, arm, q)] for m in families if (f, m, arm, q) in sj]
        if families and len(vs) == len(families):
            out[f] = float(np.mean(vs))
    return out


def contrasts(sj: dict, q: str, families) -> dict:
    out = {"families": list(families), "arms": {}, "differences": {}}
    for arm in ARMS:
        out["arms"][arm] = paired(list(arm_levels(sj, q, arm, families).values()))
    for hi, lo in CONTRASTS:
        d = file_differences(sj, q, hi, lo, families)
        rec = paired(list(d.values()), design.MARGIN[q])
        rec["files"] = d
        out["differences"][f"{hi}-{lo}"] = rec
    return out


def cross(js: dict, q: str, arm: str = "grid") -> dict:
    """The jump by whose research (rows) and who answers (columns), over the accepted runs' files, and
    the two differences it splits the families' gap into.

    The two parts add up to the gap, Sol's jump on Sol's files minus Opus's on Opus's, only when every
    accepted file has a jump from both models: with six files from each family, both parts then weight
    each family's files alike. With any jump missing, the parts need not add up, so the split reports
    neither and counts the files that lack one."""
    table: dict = {}
    for src in design.FAMILIES:
        table[src] = {}
        for fam in design.FAMILIES:
            vs = [js[(f, fam, arm, q)] for f in sources.ACCEPTED if sources.family(f) == src and (f, fam, arm, q) in js]
            table[src][fam] = float(np.mean(vs)) if vs else None
    by_file = {
        f: js[(f, "sol", arm, q)] - js[(f, "opus", arm, q)]
        for f in sources.ACCEPTED
        if (f, "sol", arm, q) in js and (f, "opus", arm, q) in js
    }
    missing = len(sources.ACCEPTED) - len(by_file)
    research, reasoning, gap = None, None, None
    if not missing:
        research = float(np.mean([table["sol"][m] - table["opus"][m] for m in design.FAMILIES]))
        reasoning = paired(list(by_file.values()))
        gap = table["sol"]["sol"] - table["opus"]["opus"]
    return {
        "arm": arm,
        "jump_by_source_then_answerer": table,
        "files_missing_a_jump": missing,
        "gap_sol_minus_opus": gap,
        "research_sol_minus_opus": research,
        "reasoning_sol_minus_opus": reasoning,
    }


def abstract_rule(pooled: dict) -> dict:
    """Whether a paper's abstract gives the research runs' jumps alone or beside the alone arm's pooled
    jumps from this test.

    The research runs' jumps stand alone only if both primary verdicts read equivalent, after Holm's
    adjustment, and on both primary questions the unadjusted 90% interval of told minus grid falls
    inside the margin. So the abstract never drops the alone arm's number while a registered verdict
    reads unresolved, different or missing. The main analysis decides; the strict one sits beside it."""
    checks = {}
    for q in design.PRIMARY:
        diffs = (pooled.get(q) or {}).get("differences", {})
        checks[f"{q}:alone-grid"] = diffs.get("alone-grid", {}).get("verdict") == "equivalent"
        checks[f"{q}:told-grid"] = bool(diffs.get("told-grid", {}).get("equivalent"))
    return {"checks": checks, "grid_alone_suffices": all(checks.values()), "gives_both_numbers": not all(checks.values())}


def analyze(rows: list[dict], reference: dict) -> dict:
    js = jumps(rows)
    sj = signed_jumps(js)
    br = bridge(js, reference)
    result: dict = {
        "note": "Model forecasts under stated scenarios, not observations. Jumps and differences are in "
        "points; signed jumps point the registered way when positive.",
        "contexts": len({r["context"] for r in rows}),
        "bridge": br,
        "pooled": {},
        "by_family": {m: {} for m in design.FAMILIES},
        "by_source": {s: {} for s in design.FAMILIES},
        "cross": {},
    }
    for q in QUESTIONS:
        # A primary question pools the models whose bridge holds. Talarico's share takes no verdict, and a
        # 0.1-point bridge can fail on noise alone, so it pools both models and reports its bridge beside them.
        counted = [m for m in design.FAMILIES if br[m][q]["holds"]] if q in design.PRIMARY else list(design.FAMILIES)
        result["pooled"][q] = contrasts(sj, q, counted) if counted else {"families": [], "arms": {}, "differences": {}}
        for m in design.FAMILIES:
            result["by_family"][m][q] = contrasts(sj, q, [m])
        for s in design.FAMILIES:
            sub = {k: v for k, v in sj.items() if sources.family(k[0]) == s}
            result["by_source"][s][q] = contrasts(sub, q, list(design.FAMILIES))
        result["cross"][q] = cross(js, q)
    name = "-".join(PRIMARY_CONTRAST)
    # Holm's family is the two primary tests, always: a question with no pooled result enters it with
    # p = 1, so the other question's test pays for both, as registered.
    recs = [result["pooled"][q].get("differences", {}).get(name, {}) for q in design.PRIMARY]
    tested = ["p_zero" in r and "p_equivalent" in r for r in recs]
    pz_holm = holm([r["p_zero"] if t else 1.0 for r, t in zip(recs, tested)])
    pe_holm = holm([r["p_equivalent"] if t else 1.0 for r, t in zip(recs, tested)])
    for r, t, pz, pe in zip(recs, tested, pz_holm, pe_holm):
        if not t:
            r["verdict"] = "no pooled result"
            continue
        r["p_zero_holm"], r["p_equivalent_holm"] = pz, pe
        # Equivalence comes first: a difference can be nonzero and still smaller than the margin.
        r["verdict"] = "equivalent" if pe < ALPHA else "different" if pz < ALPHA else "unresolved"
    result["abstract"] = abstract_rule(result["pooled"])
    return result


# ----------------------------------------------------------------------------------- replicate rule


def first_batch_spread(rows: list[dict]) -> dict:
    """From the first batch's answers: for each question and family, the pooled variance of answers
    within a cell of the isolated arms, and the pooled variance of the grid contexts' jumps."""
    cells = cell_values(rows)
    grid_jumps: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["arm"] == "grid":
            grid_jumps[(r["file"], r["family"], r["question"])][r["context"]][r["key"]] = r["value"]
    out: dict = {}
    for q in QUESTIONS:
        out[q] = {"cell": {}, "grid": {}}
        for m in design.FAMILIES:
            within = [
                float(np.var(v, ddof=1))
                for (f, fam, arm, qq), by_key in cells.items()
                if fam == m and qq == q and arm != "grid"
                for v in by_key.values()
                if len(v) >= 2
            ]
            grid = []
            for (f, fam, qq), contexts in grid_jumps.items():
                if fam == m and qq == q:
                    js = [jump([c[k] for k in KEYS]) for c in contexts.values() if all(k in c for k in KEYS)]
                    if len(js) >= 2:
                        grid.append(float(np.var(js, ddof=1)))
            if not within or not grid:
                raise ValueError(f"the first batch has too few answers for {q}, {m}")
            out[q]["cell"][m], out[q]["grid"][m] = float(np.mean(within)), float(np.mean(grid))
    return out


def rule_now(answers: list[dict] | None = None) -> tuple[int, dict | None, str | None]:
    """The replicate rule on wave 1's answers as `outputs/answers.csv` holds them, or as `answers`, rows
    already read from it: the number it picks, the spreads it measured, and why it fell back to the most
    replicates (None when it did not). With too few answers to measure a spread, the rule picks the
    most, as it does when no number meets the target."""
    rows = select(load() if answers is None else answers, max_replicate=design.R_BASE, wave=1)
    try:
        spread = first_batch_spread(rows)
    except ValueError as exc:
        return design.R_MAX, None, str(exc)
    return design.replicates_rule(spread), spread, None


def replicates_due() -> bool:
    """Whether the rule should run now: wave 1 has run and has no context due, live or in review, and
    no result exists yet. `cutoff tick` applies the rule at that point, so no person chooses when."""
    if (paths.DESIGN / "replicates.json").exists():
        return False
    metas = [store.read_meta(r["context"]) for r in store.design_rows() if r["wave"] == 1]
    if not any(m["attempts"] for m in metas):
        return False
    return not any(store.summary(m)["status"] in ("due", "live", "review") for m in metas)


def wave_1_gate() -> tuple[list[dict], list[str], str | None]:
    """Wave 1's answer rows as the rule reads them, each wave-1 context's status in the private store, and
    why the rows do not pass the checks the analysis applies (None when they pass). The rule waits for the
    blinded readings too, since an answer in review would otherwise be missing from the spreads. The
    spreads come from outputs/answers.csv, so both tables must carry their registered headers and whole
    rows, and the answers table must hold exactly the answers of wave 1's passed attempts in the store,
    each under its context's design columns and with a finite value in its question's registered range,
    with no other wave-1 row and no wave-1 context passed twice. One reading of the table serves both the
    check and the rule. `write_replicates` writes the rule's record only when the rows pass, and dispatch
    sends wave 3 only while they pass and the rule on them still gives the record's number. A table or a
    store record that cannot be read raises."""
    contexts = store.design_rows()
    wave1 = [r for r in contexts if r["wave"] == 1]
    metas = [store.read_meta(r["context"]) for r in wave1]
    status = [store.summary(m)["status"] for m in metas]
    open_ = sum(s in ("due", "live", "review") for s in status)
    if open_:
        return [], status, f"the first batch has not finished: {open_} of {len(wave1)} contexts still running or awaiting a reading"
    answers, cut, header = answer_table()
    _, cut_attempts, header_attempts = attempt_table()
    for name, ok, n in (("answers", header, cut), ("attempts", header_attempts, cut_attempts)):
        if not ok:
            return [], status, f"the header of outputs/{name}.csv differs from its registered columns: run `cutoff collect` first"
        if n:
            return [], status, f"outputs/{name}.csv holds {_rows(n)} with a missing or extra column: run `cutoff collect` first"
    ids = {r["context"] for r in wave1}
    answers = [row for row in answers if row["context"] in ids or row["wave"] == 1]
    attempts = {r["context"]: m["attempts"] for r, m in zip(wave1, metas)}
    agree = table_agreement(answers, attempts, contexts)
    off = rows_off_design(answers, contexts)
    if agree["attempts_with_wrong_rows"] or agree["rows_without_attempt"] or off:
        return [], status, (f"outputs/answers.csv does not hold exactly wave 1's passed answers ({agree['attempts_with_wrong_rows']} "
                            f"passed attempts lack their answer rows or repeat one, {agree['rows_without_attempt']} answer rows "
                            f"come from no passed attempt, {off} answer rows differ from their context's design columns): run "
                            "`cutoff collect` first")  # fmt: skip
    if bad := sum(not in_range(row) for row in answers):
        return [], status, (f"outputs/answers.csv holds {_rows(bad, 'wave-1 answer row')} whose value is not a finite number in "
                            "its question's registered range: run `cutoff collect` first")  # fmt: skip
    if twice := passed_twice(attempts):
        return [], status, (f"{twice} wave-1 context{'s hold' if twice != 1 else ' holds'} more than one passed attempt in the "
                            "private store: read their records before the rule runs")  # fmt: skip
    return answers, status, None


def write_replicates() -> int:
    """Apply the registered rule once the first batch has finished and its rows pass the analysis's checks
    (`wave_1_gate`), and record the result, once."""
    target = paths.DESIGN / "replicates.json"
    record, state, _ = load_record(target)
    if state != "missing":
        print("design/replicates.json exists already:", record["replicates"] if record else "it does not read as the rule's record")
        return 1
    answers, status, problem = wave_1_gate()
    if problem:
        print(problem)
        return 1
    r, spread, fallback = rule_now(answers)
    record = {
        "replicates": r,
        "decided_at": store.now(),
        "first_batch_contexts_passed": status.count("passed"),
        "first_batch_contexts": len(status),
        "fallback": fallback,
        "spread": spread,
        "required_se": {q: design.required_se(q) for q in design.PRIMARY},
        "projected_se": None if spread is None else {
            q: {str(k): design.projected_se(spread[q]["cell"], spread[q]["grid"], k) for k in range(design.R_BASE, design.R_MAX + 1)}
            for q in design.PRIMARY
        },
    }
    record["registration"] = registration.changes()
    store.write_atomic(target, json.dumps(record, indent=1) + "\n")
    print("\n".join(registration.describe(record["registration"])))
    print(f"replicates per cell: {r} (design/replicates.json)")
    return 0


# ------------------------------------------------------------------------------------------- report


def _pm(x, digits=1) -> str:
    return "n/a" if x is None else f"{x:+.{digits}f}"


def _ci(rec, key="ci95", digits=1) -> str:
    return "" if key not in rec else f" [{rec[key][0]:+.{digits}f}, {rec[key][1]:+.{digits}f}]"


def _standing_lines(result: dict) -> list[str]:
    """Where the design stands and which number of contexts a share the analysis used. The registered
    analysis runs once, when every condition of `main`'s completion check holds; any other run says
    INTERIM at its top and names each condition that failed."""
    d, rr = result.get("design"), result.get("replicate_rule")
    if d is None or rr is None:
        return []
    lines = []
    if not result.get("complete"):
        why = []
        if d["open"]:
            why.append(f"{d['open']} context{'s remain' if d['open'] != 1 else ' remains'} open ({d['due']} due, {d['live']} "
                       f"running, {d['review']} awaiting the reading)")  # fmt: skip
        if result.get("record_file") == "unreadable":
            why.append("design/replicates.json does not read as the replicate rule's record, so the record counts as missing")
        elif rr["recorded"] is None or rr["agree"] is False:
            why.append("the replicate rule's record is missing or disagrees with the rule")
        elif rr["used"] != rr["recorded"]:
            why.append(f"the analysis counts {rr['used']} contexts a share where the replicate rule's record says "
                       f"{rr['recorded']}")  # fmt: skip
        t, cut = result.get("tables"), result.get("rows_with_wrong_columns")
        if t and (t["attempts_with_wrong_rows"] or t["rows_without_attempt"]):
            why.append(f"the answer and attempt tables disagree ({t['attempts_with_wrong_rows']} passed attempts lack their "
                       f"answer rows or repeat one, {t['rows_without_attempt']} answer rows come from no passed attempt)")  # fmt: skip
        if off := result.get("rows_off_design"):
            why.append(f"{_rows(off, 'answer row')} {'differ' if off != 1 else 'differs'} from {'their' if off != 1 else 'its'} "
                       "context's design columns in design/contexts.csv")  # fmt: skip
        if cut and any(cut.values()):
            why.append(f"the answer and attempt tables hold cut rows ({_rows(cut['answers'], 'answer row')} and "
                       f"{_rows(cut['attempts'], 'attempt row')} with a missing or extra column)")  # fmt: skip
        for name, wrong in (result.get("wrong_header") or {}).items():
            if wrong:
                why.append(f"the header of outputs/{name}.csv differs from its registered columns")
        if bad := result.get("values_out_of_range"):
            why.append(f"{_rows(bad, 'answer row')} hold{'s' if bad == 1 else ''} a value that is not a finite number in its "
                       "question's registered range")  # fmt: skip
        if twice := result.get("contexts_passed_twice"):
            why.append(f"{twice} context{'s hold' if twice != 1 else ' holds'} more than one passed attempt")
        if not why:  # unreachable while every check that leaves the record unchecked names its own reason above
            why.append("wave 1's rows do not pass the replicate rule's checks, so its record cannot be checked")
        lines += [f"**INTERIM.** {'; '.join(why).capitalize()}. The registered analysis runs once, when no context stays "
                  "open, the answer and attempt tables are whole and agree, and the rule's record stands; nothing below "
                  "is a registered result.", ""]  # fmt: skip
    lines.append(f"The design at {rr['used']} contexts a share: {d['passed']} passed, {d['stopped']} stopped, "
                 f"{d['open']} open.")  # fmt: skip
    unchecked = "wave 1's rows do not pass the rule's checks, so the rule cannot be applied to them now"
    if result.get("record_file") == "unreadable":
        now = f"on wave 1's answers the rule gives {rr['rule_now']}" if rr["rule_now"] is not None else unchecked
        rule = ("**design/replicates.json does not read as the replicate rule's record" +
                (f"; {now}.**" if rr["wave_1_finished"] else ", and wave 1 has not finished.**"))  # fmt: skip
    elif rr["recorded"] is None:
        now = f"on its answers the rule gives {rr['rule_now']}" if rr["rule_now"] is not None else unchecked
        rule = ("The replicate rule has not run: wave 1 has not finished." if not rr["wave_1_finished"] else
                f"**The replicate rule has no record, though wave 1 has finished; {now}.**")
    elif not rr["wave_1_finished"]:
        rule = f"**The replicate rule's record says {rr['recorded']} (decided {rr['decided_at']}), though wave 1 has not finished.**"
    elif rr["agree"] is None:
        rule = (f"**The replicate rule's record says {rr['recorded']} (decided {rr['decided_at']}), but wave 1's rows do "
                "not pass the rule's checks, so the record cannot be checked against the rule now.**")  # fmt: skip
    elif rr["agree"]:
        rule = f"The replicate rule picked {rr['recorded']} on {rr['decided_at']}, and wave 1's answers still give {rr['rule_now']}."
    else:
        rule = (f"**The replicate rule's record says {rr['recorded']} (decided {rr['decided_at']}), but wave 1's "
                f"answers give {rr['rule_now']}.**")  # fmt: skip
    return lines + [rule, ""]


def report(result: dict, strict: dict | None = None, reg: dict | None = None) -> str:
    lines = [
        "# The three arms on Texas: results",
        "",
        "Model forecasts under stated scenarios, not observations. Signed jumps, in points: positive points "
        "the registered way (ERCOT's pause less likely lifted under Hinojosa; a special session more likely). "
        "Brackets hold 95% intervals over evidence files unless a line says 90%.",
        "",
        *(registration.describe(reg) + [""] if reg is not None else []),
        *_standing_lines(result),
        f"Contexts counted: {result['contexts']}.",
        "",
        "## Bridge: closed grid jump minus sealed jump (raw points)",
        "",
        "| Family | Question | Runs | Mean difference | 90% interval | Margin | Holds |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in design.FAMILIES:
        for q in QUESTIONS:
            b = result["bridge"][m][q]
            d = 2 if q == "senate_dem_share" else 1
            lines.append(
                f"| {m} | `{q}` | {b['n']} | {_pm(b.get('mean'), d)} | {_ci(b, 'ci90', d).strip()} | {design.MARGIN[q]:g} | "
                f"{'yes' if b['holds'] else 'no'} |"
            )
    lines += ["", "## The three arms (families pooled where the bridge holds)", "",
              "| Question | Families | Grid | Alone | Told | Alone − grid (90%) | Told − grid (90%) | Told − alone (90%) |",
              "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for q in QUESTIONS:
        p = result["pooled"][q]
        d = 2 if q == "senate_dem_share" else 1
        if not p["families"]:
            lines.append(f"| `{q}` | none: no bridge holds | | | | | | |")
            continue
        arms = " | ".join(f"{_pm(p['arms'][a].get('mean'), d)}{_ci(p['arms'][a], 'ci95', d)}" for a in ARMS)
        diffs = " | ".join(
            f"{_pm(p['differences'][n].get('mean'), d)}{_ci(p['differences'][n], 'ci90', d)}"
            for n in ("alone-grid", "told-grid", "told-alone")
        )
        lines.append(f"| `{q}` | {', '.join(p['families'])} | {arms} | {diffs} |")
    lines += ["", "## Primary tests: alone minus grid", "",
              "| Question | Difference | 90% interval | Margin | Equivalence p (Holm) | Zero p (Holm) | Verdict |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for q in design.PRIMARY:
        r = result["pooled"][q].get("differences", {}).get("alone-grid", {})
        if "p_zero_holm" not in r:
            lines.append(f"| `{q}` | no pooled result | | | | | |")
            continue
        lines.append(
            f"| `{q}` | {_pm(r['mean'])} | {_ci(r, 'ci90').strip()} | {r['margin']:g} | {r['p_equivalent']:.3f} "
            f"({r['p_equivalent_holm']:.3f}) | {r['p_zero']:.3f} ({r['p_zero_holm']:.3f}) | {r['verdict']} |"
        )
    a = result["abstract"]
    lines += ["", "## What the abstract reports", "",
              ("The research runs' jumps alone: both primary verdicts read equivalent, and both told-minus-grid 90% "
               "intervals fall inside the margin."
               if a["grid_alone_suffices"] else
               "The research runs' jumps beside the alone arm's pooled jumps: "
               + ", ".join(k for k, ok in a["checks"].items() if not ok) + " did not show equivalence."),
              "", "## Each family alone", "",
              "| Family | Question | Grid | Alone | Told | Alone − grid (90%) | Told − grid (90%) |", "|---|---|---|---|---|---|---|"]  # fmt: skip
    for m in design.FAMILIES:
        for q in QUESTIONS:
            p = result["by_family"][m][q]
            d = 2 if q == "senate_dem_share" else 1
            arms = " | ".join(f"{_pm(p['arms'][a].get('mean'), d)}{_ci(p['arms'][a], 'ci95', d)}" for a in ARMS)
            diffs = " | ".join(
                f"{_pm(p['differences'][n].get('mean'), d)}{_ci(p['differences'][n], 'ci90', d)}" for n in ("alone-grid", "told-grid")
            )
            lines.append(f"| {m} | `{q}` | {arms} | {diffs} |")
    lines += ["", "## Whose research, who answers (grid arm, accepted runs' files, raw jumps)", "",
              "| Question | Opus files, Opus answers | Opus files, Sol answers | Sol files, Opus answers | Sol files, Sol answers | Research: Sol − Opus files | Reasoning: Sol − Opus answers |",
              "|---|---|---|---|---|---|---|"]  # fmt: skip
    for q in QUESTIONS:
        c = result["cross"][q]
        t = c["jump_by_source_then_answerer"]
        d = 2 if q == "senate_dem_share" else 1
        rs = c["reasoning_sol_minus_opus"]
        split = (f"{_pm(c['research_sol_minus_opus'], d)} | {_pm(rs.get('mean'), d)}{_ci(rs, 'ci95', d)}" if rs is not None
                 else f"no split: {c['files_missing_a_jump']} file(s) lack a model's jump | no split")  # fmt: skip
        lines.append(
            f"| `{q}` | {_pm(t['opus']['opus'], d)} | {_pm(t['opus']['sol'], d)} | {_pm(t['sol']['opus'], d)} | {_pm(t['sol']['sol'], d)} | "
            f"{split} |"
        )
    if strict is not None:
        lines += ["", "## Without repaired answers or answers whose prior context needed a reading", "",
                  f"Contexts counted: {strict['contexts']}.", "",
                  "| Question | Alone − grid | 90% interval | Verdict |", "|---|---|---|---|"]  # fmt: skip
        for q in design.PRIMARY:
            r = strict["pooled"][q].get("differences", {}).get("alone-grid", {})
            lines.append(f"| `{q}` | {_pm(r.get('mean'))} | {_ci(r, 'ci90').strip()} | {r.get('verdict', 'n/a')} |")
    return "\n".join(lines) + "\n"


def attempt_table(data: bytes | None = None) -> tuple[dict[str, list[dict]], int, bool]:
    """{context: [{attempt, state}]} from the whole rows of `outputs/attempts.csv` (or of `data`, its
    bytes already read; None when it is missing), how many rows are not whole, and whether its header
    is `collect.ATTEMPT_COLUMNS`; empty before any attempt. A context whose attempt row is cut reads as
    having one attempt fewer."""
    out: dict = defaultdict(list)
    if data is None:
        try:
            data = regular_bytes(paths.OUTPUTS / "attempts.csv")
        except FileNotFoundError:
            return {}, 0, True
    rows, cut, header = read_table(data, collect.ATTEMPT_COLUMNS)
    for row in rows:
        out[row["context"]].append({"attempt": row["attempt"], "state": row["state"]})
    return dict(out), cut, header


def attempt_states() -> dict[str, list[dict]]:
    """{context: [{attempt, state}]} from `outputs/attempts.csv`; empty before any attempt."""
    return attempt_table()[0]


def read_record(data: bytes | None) -> tuple[dict | None, str]:
    """The replicate rule's record from the bytes of `design/replicates.json` (None when the file is
    missing), and whether the file is `missing`, `reads`, or is `unreadable`: the one decoder of the record,
    which dispatch uses too (`load_record`). A file reads only as UTF-8 with no byte-order mark, holding a
    JSON object with no NaN, Infinity or -Infinity at any depth (`decode_json`), whose "replicates" is an
    integer, not true or false, from 3 to 6. Any other file counts as a missing record, and reading it
    never raises."""
    if data is None:
        return None, "missing"
    try:
        # Strict UTF-8: UTF-16, UTF-32 and stray bytes raise here, and `json.loads` refuses text that opens
        # with a byte-order mark, which it would skip in bytes.
        record = decode_json(data.decode("utf-8"))
    except (ValueError, RecursionError):
        return None, "unreadable"
    n = record.get("replicates") if isinstance(record, dict) else None
    if not isinstance(n, int) or not design.R_BASE <= n <= design.R_MAX:  # JSON's true and false read as 1 and 0
        return None, "unreadable"
    return record, "reads"


def load_record(path: Path | None = None) -> tuple[dict | None, str, bytes | None]:
    """`design/replicates.json` (or `path`) read once and decoded by `read_record`: the record, whether the
    file is missing, reads or is unreadable, and the bytes read (None when none were). With no file there
    the record is missing. Anything there that is not a regular file (a folder, a FIFO, a device), or a file
    that cannot be opened, is unreadable, and no byte of it is read. It opens without waiting for a FIFO's
    writer, so it never blocks, and it never raises."""
    try:
        fd = os.open(paths.DESIGN / "replicates.json" if path is None else path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        return None, "missing", None
    except OSError:
        return None, "unreadable", None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "unreadable", None
        with open(fd, "rb", closefd=False) as fh:
            data = fh.read()
    except OSError:
        return None, "unreadable", None
    finally:
        os.close(fd)
    return (*read_record(data), data)


def design_table(data: bytes) -> list[dict]:
    """The rows of `design/contexts.csv` from its bytes, read as `store.design_rows` reads the file."""
    rows = list(csv.DictReader(_text(data)))
    for r in rows:
        r["replicate"], r["wave"], r["order"] = int(r["replicate"]), int(r["wave"]), int(r["order"])
    return sorted(rows, key=lambda r: r["order"])


def _rel(path: Path) -> str | None:
    """A path by its place under the repository's root, as the registration names it; None outside it."""
    try:
        return Path(path).resolve().relative_to(paths.ROOT.resolve()).as_posix()
    except ValueError:
        return None


def read_tables() -> dict:
    """One reading of every file the analysis rests on: every whole answer row, each context's attempts,
    the replicate rule's record and whether its file reads, the design's contexts, the sealed runs'
    jumps, how many rows of each public table have a missing or extra column, whether each table's
    header is its registered one, and the SHA-256 of each file's bytes by its path from the root
    (`read`). `main` takes the main and strict analyses, the rule, the completion check and the report
    on the registration from this one reading, so a collection or an edit that lands meanwhile cannot
    give them two different states."""
    files = {"answers": paths.OUTPUTS / "answers.csv", "attempts": paths.OUTPUTS / "attempts.csv",
             "record": paths.DESIGN / "replicates.json", "contexts": paths.DESIGN / "contexts.csv",
             "reference": paths.DESIGN / "reference.json"}  # fmt: skip
    data: dict = {}
    for name, path in files.items():
        if name == "record":  # a folder or a file that cannot be opened counts as unreadable, as dispatch counts it
            record, record_file, data[name] = load_record(path)
            continue
        try:
            data[name] = regular_bytes(path)
        except FileNotFoundError:
            if name != "attempts":  # the analysis cannot run without the others
                raise
            data[name] = None
    (answers, cut_answers, header_answers) = answer_table(data=data["answers"])
    (attempts, cut_attempts, header_attempts) = attempt_table(data["attempts"]) if data["attempts"] is not None else ({}, 0, True)
    read = {rel: hashlib.sha256(data[name]).hexdigest() for name, path in files.items()
            if data[name] is not None and (rel := _rel(path)) is not None}  # fmt: skip
    return {"answers": answers, "attempts": attempts, "record": record, "record_file": record_file,
            "contexts": design_table(data["contexts"]), "reference": decode_json(data["reference"]),
            "wrong_columns": {"answers": cut_answers, "attempts": cut_attempts},
            "wrong_header": {"answers": not header_answers, "attempts": not header_attempts}, "read": read}  # fmt: skip


# What an answer row copies from its context's row of the design.
DESIGN_COLUMNS = ("file", "source_family", "family", "arm", "cell", "replicate", "wave")


def table_agreement(answers: list[dict], attempts: dict, contexts: list[dict] | None = None) -> dict:
    """Whether the answers table holds exactly the passed attempts' answers: one row for each question at
    each key of every attempt the attempts table marks passed, whose context `design/contexts.csv` (or
    `contexts`, rows read from it) holds, and no other row. `collect` writes both tables from one state
    of the store and a passed attempt's answer never changes, so the two tables agree exactly when they
    show one collection, whichever of them was read first. Whether each row carries its context's
    design columns is a separate check (`rows_off_design`)."""
    contexts = {row["context"]: row for row in (store.design_rows() if contexts is None else contexts)}
    passed = {(c, str(a["attempt"])) for c, atts in attempts.items() for a in atts if a["state"] == "passed"}
    held: dict = defaultdict(Counter)
    for r in answers:
        held[(r["context"], str(r["attempt"]))][(r["question"], r["key"])] += 1
    wrong = 0
    for c, a in passed:
        row = contexts.get(c)
        keys = () if row is None else KEYS if row["arm"] == "grid" else (row["cell"],)
        wrong += row is None or held.get((c, a)) != Counter((q, k) for q in QUESTIONS for k in keys)
    stray = sum(sum(n.values()) for at, n in held.items() if at not in passed)
    return {"passed_attempts": len(passed), "attempts_with_wrong_rows": wrong, "rows_without_attempt": stray}


def rows_off_design(answers: list[dict], contexts: list[dict] | None = None) -> int:
    """How many answer rows name no context of the design, or differ in a design column from their
    context's row of `design/contexts.csv` (or `contexts`, rows read from it). Such a row is not its
    context's answer: the analysis groups and counts answers by those columns."""
    by_id = {row["context"]: row for row in (store.design_rows() if contexts is None else contexts)}
    return sum((row := by_id.get(r["context"])) is None or any(str(r[c]) != str(row[c]) for c in DESIGN_COLUMNS) for r in answers)


def replicates_used(record: dict | None) -> int:
    """The number of contexts a share the analysis counts: the rule's record, or the base before it."""
    return int(record["replicates"]) if record else design.R_BASE


def design_counts(r: int, attempts: dict | None = None, contexts: list[dict] | None = None) -> dict:
    """Where every context of the design stands, up to `r` contexts a share, from the public tables
    (`design/contexts.csv` and `outputs/attempts.csv`, or `contexts` and `attempts` read from them), so a
    reader without the private store gets the same counts. `open` counts the contexts still due, live or
    awaiting the reading."""
    attempts = attempt_states() if attempts is None else attempts
    counts = dict.fromkeys(("passed", "stopped", "due", "live", "review"), 0)
    for row in store.design_rows() if contexts is None else contexts:
        if row["replicate"] <= r:
            counts[store.summary({"context": row["context"], "attempts": attempts.get(row["context"], [])})["status"]] += 1
    counts["open"] = counts["due"] + counts["live"] + counts["review"]
    return counts


def checked_rows(tables: dict) -> list[dict] | None:
    """Wave 1's answer rows from this run's one reading of the public tables (`read_tables`) when they pass the
    checks the rule's own gate applies before it writes the record (`wave_1_gate`), and None when they fail one:
    each table under its registered header with every row whole, the answers table holding exactly wave 1's
    passed answers, each under its context's design columns and with a finite value in its question's
    registered range, and no wave-1 context passed twice. Only such rows can show whether the record agrees
    with the rule. Rows that fail a check keep the run interim for that check's own reason."""
    if any(tables["wrong_header"].values()) or any(tables["wrong_columns"].values()):
        return None
    wave1 = [row for row in tables["contexts"] if row["wave"] == 1]
    ids = {row["context"] for row in wave1}
    answers = [row for row in tables["answers"] if row["context"] in ids or row["wave"] == 1]
    attempts = {c: atts for c, atts in tables["attempts"].items() if c in ids}
    agree = table_agreement(answers, attempts, tables["contexts"])
    if (agree["attempts_with_wrong_rows"] or agree["rows_without_attempt"] or rows_off_design(answers, tables["contexts"])
            or not all(in_range(row) for row in answers) or passed_twice(attempts)):  # fmt: skip
        return None
    return answers


def replicate_record(r: int, tables: dict | None = None) -> dict:
    """The number of contexts a share this analysis uses, beside what the rule's record says and what the rule
    gives now on wave 1's rows, all from `tables` (`read_tables`). Once wave 1 has finished, the record is
    checked only when wave 1's rows pass the gate's checks (`checked_rows`): then `agree` says whether the rule
    on them gives the record's number, which it does unless someone skipped the rule or edited its record.
    Otherwise `rule_now` and `agree` are None: the record is unchecked, and the failed check is the run's
    reason to stay interim."""
    tables = read_tables() if tables is None else tables
    recorded, attempts = tables["record"], tables["attempts"]
    wave1 = [row for row in tables["contexts"] if row["wave"] == 1 and row["replicate"] <= design.R_BASE]
    states = [store.summary({"context": row["context"], "attempts": attempts.get(row["context"], [])})["status"] for row in wave1]
    ran = any(attempts.get(row["context"]) for row in wave1)
    finished = ran and not any(s in ("due", "live", "review") for s in states)
    rows = checked_rows(tables) if finished else None
    now = rule_now(rows)[0] if rows is not None else None
    if not finished:
        agree = recorded is None
    else:
        agree = None if rows is None else (recorded is not None and recorded["replicates"] == now)
    return {
        "used": r,
        "recorded": recorded["replicates"] if recorded else None,
        "decided_at": recorded.get("decided_at") if recorded else None,
        "wave_1_finished": finished,
        "rule_now": now,
        "agree": agree,
    }


# What a run that raises leaves in place of its results: fixed words, so no earlier result stands beside it.
UNREAD = ("The last run of `cutoff analyze` could not read its inputs and stopped before it wrote any result; "
          "nothing here is a registered result.")  # fmt: skip
RESULTS = ("results.md", "results.json")  # what `main` writes in outputs/


def _unread() -> None:
    """Replace each results file with the INTERIM note; a failure here never hides the run's own error."""
    notes = {"results.md": f"# The three arms on Texas: results\n\n**INTERIM.** {UNREAD}\n",
             "results.json": json.dumps({"complete": False, "interim": UNREAD}, indent=1) + "\n"}  # fmt: skip
    for name in RESULTS:
        try:
            store.write_atomic(paths.OUTPUTS / name, notes[name])
        except OSError:
            pass


def main() -> int:
    """Run the analysis and write `outputs/results.json` and `outputs/results.md`. A run that raises
    first replaces both with the INTERIM note, so no earlier result stands as this run's."""
    try:
        return _main()
    except BaseException:
        _unread()
        raise


def _main() -> int:
    # One reading of every file gives every number below: main, strict, the rule, the completion check
    # and the report on the registration never see two states, even when a collection runs meanwhile.
    tables = read_tables()
    reference = tables["reference"]
    r = replicates_used(tables["record"])
    # A value that is not a finite number in its question's range counts for nothing and keeps the run interim.
    good = [row for row in tables["answers"] if in_range(row)]
    result = analyze(select(good, max_replicate=r), reference)
    strict = analyze(select(good, max_replicate=r, strict=True), reference)
    result["replicates"] = r
    result["design"] = design_counts(r, tables["attempts"], tables["contexts"])
    result["replicate_rule"] = replicate_record(r, tables)
    result["record_file"] = tables["record_file"]
    result["tables"] = table_agreement(tables["answers"], tables["attempts"], tables["contexts"])
    result["rows_off_design"] = rows_off_design(tables["answers"], tables["contexts"])
    result["rows_with_wrong_columns"] = tables["wrong_columns"]
    result["wrong_header"] = tables["wrong_header"]
    result["values_out_of_range"] = len(tables["answers"]) - len(good)
    result["contexts_passed_twice"] = passed_twice(tables["attempts"])
    # Complete: no counted context stays open, each table has its registered header and every row of it
    # is whole, the answers table holds exactly the passed attempts' answers, each under its context's
    # design columns with a finite value in its question's range, no context passed twice, and the number
    # of contexts a share is the one on the rule's own record, which still agrees with the rule. Tables
    # from two collections, a table cut inside a row or under another header, a value out of range, a
    # context passed twice, or a missing, unreadable or edited record leave the run interim.
    rule, agree = result["replicate_rule"], result["tables"]
    rows_agree = (not agree["attempts_with_wrong_rows"] and not agree["rows_without_attempt"] and not result["rows_off_design"]
                  and not result["values_out_of_range"] and not result["contexts_passed_twice"])  # fmt: skip
    whole = not any(result["rows_with_wrong_columns"].values()) and not any(result["wrong_header"].values())
    record_stands = rule["recorded"] is not None and rule["agree"] and rule["used"] == rule["recorded"]
    result["complete"] = result["design"]["open"] == 0 and rows_agree and whole and record_stands
    for key in ("replicates", "design", "replicate_rule", "record_file", "tables", "rows_off_design", "rows_with_wrong_columns",
                "wrong_header", "values_out_of_range", "contexts_passed_twice", "complete"):  # fmt: skip
        strict[key] = result[key]
    # The registration's own check reads the same tables to see whether any context went out; here this
    # run's one reading says so. It judges each registered file this run read by the bytes it read.
    sent = bool(tables["answers"] or tables["attempts"] or any(tables["wrong_columns"].values()))
    reg = registration.changes(sent=sent, read=tables["read"])
    paths.OUTPUTS.mkdir(exist_ok=True)
    # allow_nan=False: a run that would write NaN or an infinity raises, and `main` leaves the fixed note instead.
    both = json.dumps({"registration": reg, "main": result, "strict": strict}, indent=1, allow_nan=False)
    (paths.OUTPUTS / "results.json").write_text(both + "\n")
    text = report(result, strict, reg)
    (paths.OUTPUTS / "results.md").write_text(text)
    print(text)
    return 0

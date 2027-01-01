"""Send contexts as batches, collect their answers, and keep the record of both.

- `PRIVATE/batches.jsonl` gets one line before a batch goes out (its contexts) and one after (the
  provider's id for it). A line with no id after it means a send broke off half way, and nothing else goes
  out until a person checks the provider's list of batches and adds the line by hand: the batch's id, or
  "none" when no batch exists.
- `PRIVATE/raw/<batch>.jsonl` keeps the provider's result lines as they came. Its file marks a batch collected.
- `outputs/batches.csv` holds one row for each send, `outputs/attempts.csv` one for each context in each collected
  batch, and `outputs/answers.csv` the numbers of each passed answer. `send` and `collect` first rewrite all three
  from the private files, so they cannot drift, and a crash between two writes mends itself. Both stop when
  `outputs/` knows of a send or an attempt that the private record lacks: that record is old, or another study's.

One `send` or `collect` runs at a time. `send` stays under its dollar cap even if every reply it has out, and
every one it adds, runs to the output limit; what does not fit waits for the next send.

A context is open until one answer passes or three fail. An attempt that brings back no reply counts as
neither, and the context goes out again. Nothing here prints a forecast.
"""

from __future__ import annotations

import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone

from . import paths, providers, registration
from .answer import AnswerError, extract, forecasts
from .design import MAX_FAILED, MAX_OUTPUT_TOKENS, MODELS
from .jump import KEYS, answer_value

ATTEMPTS = ("context", "batch", "state", "problem", "note", "served", "input_tokens", "output_tokens", "reasoning_tokens", "cached_tokens", "written_tokens")
BATCHES = ("send", "model", "at", "contexts", "batch")
ANSWERS = ("context", "question", "cell", "value", "raw")
FRAMING = 1000  # tokens: more than a provider adds around one message
NO_BATCH = "none"  # a broken send that a person found to have made no batch
FIRST_BATCH_PASS = 12  # of 14, at least one of them from the grid arm
NO_NOTE = ("", "none", "n/a", "null")  # notes that say nothing, in lower case and without a full stop


def _rows(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write(path, text: str) -> None:
    """Write a whole file or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    part.replace(path)


def _csv(columns, rows) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def contexts() -> dict[str, dict]:
    return {r["context"]: r for r in _rows(paths.DESIGN / "contexts.csv")}


def attempts() -> list[dict]:
    return _rows(paths.OUTPUTS / "attempts.csv")


def answers() -> list[dict]:
    return _rows(paths.OUTPUTS / "answers.csv")


def _ledger():
    return paths.PRIVATE / "batches.jsonl"


def ledger() -> list[dict]:
    """Every send: {"send", "model", "at", "contexts", "batch"}, where "batch" is None after a broken send."""
    out: dict[int, dict] = {}
    for line in _ledger().read_text().splitlines() if _ledger().exists() else []:
        d = json.loads(line)
        if "contexts" in d:
            if d["send"] in out:
                raise SystemExit("the record of batches names a send twice")
            out[d["send"]] = {**d, "batch": None}
        elif d["send"] not in out or out[d["send"]]["batch"] is not None:
            raise SystemExit("the record of batches gives a batch to no send, or a second one to a send")
        elif d["batch"] != NO_BATCH and d["batch"] in {b["batch"] for b in out.values()}:
            raise SystemExit("the record of batches names a batch twice")
        else:
            out[d["send"]]["batch"] = d["batch"]
    return list(out.values())


def sent() -> list[dict]:
    """Every send that made a batch, or may have."""
    return [b for b in ledger() if b["batch"] != NO_BATCH]


def _log(record: dict) -> None:
    _ledger().parent.mkdir(parents=True, exist_ok=True)
    with _ledger().open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _own_store() -> None:
    """Stop unless the private record covers every send and attempt that `outputs/` knows of."""
    mine = {(str(b["send"]), b["at"]): b["batch"] for b in ledger()}
    listed = _rows(paths.OUTPUTS / "batches.csv")
    known = all((r["send"], r["at"]) in mine and r["batch"] in ("", mine[r["send"], r["at"]]) for r in listed)
    if not known or {a["batch"] for a in attempts()} - set(mine.values()):
        raise SystemExit(f"outputs/ knows of batches that {_ledger()} lacks: this is not the study's own store, or not all of it")


@contextmanager
def alone():
    """Hold the study's one lock, with the output tables up to date, or stop."""
    paths.PRIVATE.mkdir(parents=True, exist_ok=True)
    with (paths.PRIVATE / "lock").open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another send or collect is running") from None
        _own_store()
        rebuild()
        yield


def _raw(batch: str):
    return paths.PRIVATE / "raw" / f"{batch}.jsonl"


def waiting() -> list[dict]:
    """The batches sent and not yet collected."""
    return [b for b in sent() if b["batch"] is None or not _raw(b["batch"]).exists()]


def open_contexts(model: str) -> list[dict]:
    """The contexts that still need an answer and are in no batch now."""
    rows = attempts()
    passed = {a["context"] for a in rows if a["state"] == "passed"}
    failed = Counter(a["context"] for a in rows if a["state"] == "failed")
    out = {c for b in waiting() for c in b["contexts"]}
    return [
        c
        for cid, c in contexts().items()
        if c["model"] == model and cid not in passed and cid not in out and failed[cid] < MAX_FAILED
    ]


def spent(model: str) -> float:
    """What a model's replies cost. One that came without its token counts costs the most it could."""
    design, out = contexts(), 0.0
    for a in attempts():
        if design[a["context"]]["model"] == model:
            used = [a[f"{k}_tokens"] for k in ("input", "output", "cached", "written")]
            out += providers.cost(model, *map(int, used)) if used[0] else ceiling(design[a["context"]])
    return out


def ceiling(context: dict) -> float:
    """The most one context can cost: a token for every byte of its prompt, and a reply that runs to the limit."""
    size = {r["prompt"]: int(r["bytes"]) for r in _rows(paths.DESIGN / "prompts.csv")}
    tokens = size[context["prompt"]] + FRAMING
    return providers.cost(context["model"], tokens, MAX_OUTPUT_TOKENS, written=tokens)


def prompt_text(prompt: str, digest: str) -> str:
    text = (paths.PRIVATE / "prompts" / f"{prompt}.md").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"prompt {prompt} differs from design/prompts.csv")
    return text


def choose(model: str) -> list[dict]:
    """What may go out next: the first 14 contexts until each has come back with an answer, then, if 12 of them
    passed and one of those is a grid answer, every other open context."""
    first = {cid for cid, c in contexts().items() if c["model"] == model and c["batch"] == "first"}
    back = {a["context"] for a in attempts() if a["state"] != "none"}
    opened = open_contexts(model)
    if not first <= back:
        return [c for c in opened if c["context"] in first - back]
    passed = first & {a["context"] for a in attempts() if a["state"] == "passed"}
    grid = sum(contexts()[c]["arm"] == "grid" for c in passed)
    if len(passed) < FIRST_BATCH_PASS or not grid:
        raise SystemExit(f"{model}: {len(passed)} of {len(first)} first answers passed, {grid} of 2 in the grid; find out why before more go out")
    return opened


def send(model: str, cap: float, organization: str, limit: int | None = None, api=None) -> str:
    registration.check()
    if not (math.isfinite(cap) and cap > 0):
        raise SystemExit("the cap must be a number of dollars above 0")
    if limit is not None and limit < 1:
        raise SystemExit("the limit must be 1 or more")
    with alone():
        if any(b["batch"] is None for b in sent()):
            raise SystemExit("a send broke off half way: check the provider's list of batches first")
        provider, design = MODELS[model]["provider"], contexts()
        used = sum(spent(m) for m in MODELS if MODELS[m]["provider"] == provider)
        out = [design[c] for b in waiting() if MODELS[b["model"]]["provider"] == provider for c in b["contexts"]]
        most = used + sum(map(ceiling, out))
        chosen, opened = [], choose(model)
        for c in opened[:limit]:
            if most + ceiling(c) > cap:
                break
            most += ceiling(c)
            chosen.append(c)
        if not opened:
            return f"{model}: nothing to send"
        if not chosen:
            raise SystemExit(f"{provider}: ${used:.2f} spent, and the next context could pass the ${cap:.2f} cap")
        digests = {r["prompt"]: r["sha256"] for r in _rows(paths.DESIGN / "prompts.csv")}
        lines = [
            providers.request(model, c["context"], prompt_text(c["prompt"], digests[c["prompt"]])) for c in chosen
        ]
        api = api or providers.client(model)
        found = api.organization()
        if not found or found != organization:
            raise SystemExit(f"{model}: the key belongs to organization {found!r}, not {organization!r}")
        n = len(ledger()) + 1
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _log({"send": n, "model": model, "at": now, "contexts": [c["context"] for c in chosen]})
        _write_batches()
        batch = api.send(lines)
        _log({"send": n, "batch": batch})
        _write_batches()
        return f"{model}: sent {len(chosen)} of {len(opened)} open contexts; {provider} ${used:.2f} spent, ${most:.2f} at the very most, cap ${cap:.2f}"


def note(text: str) -> str:
    """What a passed answer says in `forecaster.notes`, or nothing when it says "none"."""
    who = extract(text).get("forecaster")
    said = who.get("notes") if isinstance(who, dict) else None
    said = "" if said is None else said if isinstance(said, str) else json.dumps(said)
    return "" if said.strip().rstrip(".").lower() in NO_NOTE else said.strip()


def served_by(name: str, model: str) -> bool:
    """Whether the provider's name for the model that replied is this model's id, alone or with a date after it."""
    m = re.fullmatch(re.escape(MODELS[model]["id"]) + r"(?:-(\d{4}-\d{2}-\d{2}|\d{8}))?", name)
    if not m or not m[1]:
        return bool(m)
    try:
        return bool(date.fromisoformat(m[1]))
    except ValueError:
        return False


def grade(record: dict, context: dict) -> tuple[dict, list[dict]]:
    """One attempt's row, and its answer rows when it passes."""
    state, problem, said, rows = "none", record["problem"], "", []
    if record["state"] == "cut":
        state = "failed"
    elif record["state"] == "answer":
        keys = KEYS if context["cell"] == "all" else (context["cell"],)
        try:
            if not served_by(record["served"], context["model"]):
                raise AnswerError("another model served the reply")
            values = forecasts(record["text"], keys)
            state, said = "passed", "some" if note(record["text"]) else "none"
            rows = [
                {"context": context["context"], "question": q, "cell": k, "value": repr(answer_value(q, v)), "raw": json.dumps(v)}
                for (q, k), v in values.items()
            ]  # fmt: skip
        except AnswerError as e:
            state, problem = "failed", str(e)
    attempt = {
        "context": context["context"],
        "state": state,
        "problem": problem,
        "note": said,
        "served": record["served"],
        **{f"{k}_tokens": record[k] for k in providers.TOKENS},
    }
    return attempt, rows


def graded(batch: dict, lines: list[dict]) -> list[tuple[dict, list[dict]]]:
    """Each sent context's attempt and answers, once the results match what was sent."""
    design, read = contexts(), providers.READ[MODELS[batch["model"]]["provider"]]
    try:
        records = [read(x) for x in lines]
    except (AttributeError, KeyError, TypeError) as e:
        raise SystemExit(f"{batch['batch']}: a result line has a form we cannot read ({type(e).__name__})") from None
    by_context = {r["context"]: r for r in records}
    if len(by_context) != len(records) or not set(by_context) <= set(batch["contexts"]):
        raise SystemExit(f"{batch['batch']}: its results do not match the contexts sent")
    gone = lambda cid: providers.record(cid, "none", problem="the provider returned no line")  # noqa: E731
    return [grade(by_context.get(cid) or gone(cid), design[cid]) for cid in batch["contexts"]]


def _write_batches() -> None:
    _write(paths.OUTPUTS / "batches.csv", _csv(BATCHES, [{**b, "contexts": len(b["contexts"])} for b in ledger()]))


def rebuild() -> None:
    """Write the output tables from the private files, each batch in the order it was sent."""
    tried, values = [], []
    for b in sent():
        if b["batch"] and _raw(b["batch"]).exists():
            for attempt, rows in graded(b, [json.loads(x) for x in _raw(b["batch"]).read_text().splitlines()]):
                tried.append({**attempt, "batch": b["batch"]})
                values += rows
    _write_batches()
    _write(paths.OUTPUTS / "answers.csv", _csv(ANSWERS, values))
    _write(paths.OUTPUTS / "attempts.csv", _csv(ATTEMPTS, tried))


def notes() -> dict[str, str]:
    """{context: its note} for the passed answers that say something there, once no context is open."""
    if any(open_contexts(m) for m in MODELS) or waiting():
        raise SystemExit("contexts are still open: read the notes when none is")
    want = {(a["batch"], a["context"]) for a in attempts() if a["note"] == "some"}
    out = {}
    for b in sent():
        read = providers.READ[MODELS[b["model"]]["provider"]]
        for x in _raw(b["batch"]).read_text().splitlines():
            r = read(json.loads(x))
            if (b["batch"], r["context"]) in want:
                out[r["context"]] = note(r["text"])
    return out


def collect(model: str, api=None) -> list[str]:
    said = []
    with alone():
        for b in waiting():
            if b["model"] != model or b["batch"] is None:
                continue
            api = api or providers.client(model)
            try:
                lines = api.fetch(b["batch"])
            except providers.Incomplete as e:
                said.append(f"{model}: {b['batch']}: {e}")
                continue
            if lines is None:
                said.append(f"{model}: {b['batch']} still runs")
                continue
            text = "".join(json.dumps(x) + "\n" for x in lines)
            try:
                graded(b, lines)
            except SystemExit:
                _write(_raw(f"{b['batch']}.rejected"), text)  # kept to look into; the batch stays uncollected
                raise
            _write(_raw(b["batch"]), text)
            rebuild()
            states = Counter(a["state"] for a in attempts() if a["batch"] == b["batch"])
            said.append(f"{model}: {b['batch']} came back with " + ", ".join(f"{n} {s}" for s, n in states.items()))
    return said


def status() -> list[str]:
    out = []
    for model in MODELS:
        mine = {cid for cid, c in contexts().items() if c["model"] == model}
        rows = [a for a in attempts() if a["context"] in mine]
        passed = sum(a["state"] == "passed" for a in rows)
        problems = Counter(a["problem"] for a in rows if a["state"] != "passed")
        flying = sum(len(b["contexts"]) for b in waiting() if b["model"] == model)
        line = f"{model}: {passed} of {len(mine)} passed, {flying} out, {len(open_contexts(model))} open, ${spent(model):.2f} spent"
        out.append(line)
        if rows:
            told = [a for a in rows if int(a["output_tokens"] or 0)]
            mean = lambda k: sum(int(a[k]) for a in told) / (len(told) or 1)  # noqa: E731
            out.append(f"  tokens a reply: {mean('input_tokens'):,.0f} in, {mean('output_tokens'):,.0f} out, {mean('reasoning_tokens'):,.0f} of them reasoning")
        out += [f"  {n} x {p}" for p, n in problems.most_common()]
    return out

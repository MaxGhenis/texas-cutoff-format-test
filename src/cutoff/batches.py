"""Send contexts as batches, collect their answers, and keep the record of both.

- `PRIVATE/batches.jsonl` gets one line before a batch goes out (its contexts) and one after (the
  provider's id for it). A line with no id after it means a send broke off half way, and nothing else goes
  out until a person checks the provider's list of batches and adds the line by hand: the batch's id, or
  "none" when no batch exists.
- `PRIVATE/raw/<batch>.jsonl` keeps the provider's result lines as they came. Its file marks a batch collected.
- `outputs/attempts.csv` holds one row for each context in each collected batch, and `outputs/answers.csv` the
  numbers of each passed answer. `send` and `collect` first rewrite both from the raw lines, so neither can
  drift, and a crash between two writes mends itself.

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
from datetime import datetime, timezone

from . import paths, providers, registration
from .answer import AnswerError, extract, forecasts
from .design import MAX_FAILED, MAX_OUTPUT_TOKENS, MODELS
from .jump import KEYS, answer_value

ATTEMPTS = ("context", "batch", "state", "problem", "note", "served", "input_tokens", "output_tokens", "reasoning_tokens")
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


def sent() -> list[dict]:
    """Every batch sent: {"send", "model", "contexts", "batch"}, where "batch" is None after a broken send."""
    out: dict[int, dict] = {}
    for line in _ledger().read_text().splitlines() if _ledger().exists() else []:
        d = json.loads(line)
        if "contexts" in d:
            if d["send"] in out:
                raise SystemExit("the record of batches names a send twice")
            out[d["send"]] = {**d, "batch": None}
        else:
            out[d["send"]]["batch"] = d["batch"]
    return [b for b in out.values() if b["batch"] != NO_BATCH]


def _log(record: dict) -> None:
    _ledger().parent.mkdir(parents=True, exist_ok=True)
    with _ledger().open("a") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def alone():
    """Hold the study's one lock, with both output tables up to date, or stop."""
    paths.PRIVATE.mkdir(parents=True, exist_ok=True)
    with (paths.PRIVATE / "lock").open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another send or collect is running") from None
        if attempts() and not _ledger().exists():
            raise SystemExit(f"outputs/ holds attempts, and {_ledger()} does not exist: this is not the study's own store")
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
    design = contexts()
    return sum(
        providers.cost(model, int(a["input_tokens"]), int(a["output_tokens"]))
        for a in attempts()
        if design[a["context"]]["model"] == model
    )


def ceiling(context: dict) -> float:
    """The most one context can cost: a token for every byte of its prompt, and a reply that runs to the limit."""
    size = {r["prompt"]: int(r["bytes"]) for r in _rows(paths.DESIGN / "prompts.csv")}
    return providers.cost(context["model"], size[context["prompt"]] + FRAMING, MAX_OUTPUT_TOKENS)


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
        if found != organization:
            raise SystemExit(f"{model}: the key belongs to organization {found!r}, not {organization!r}")
        n = sum("contexts" in x for x in _ledger().read_text().splitlines()) + 1 if _ledger().exists() else 1
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _log({"send": n, "model": model, "at": now, "contexts": [c["context"] for c in chosen]})
        batch = api.send(lines)
        _log({"send": n, "batch": batch})
        return f"{model}: sent {len(chosen)} of {len(opened)} open contexts; {provider} ${used:.2f} spent, ${most:.2f} at the very most, cap ${cap:.2f}"


def note(text: str) -> str:
    """What a passed answer says in `forecaster.notes`, or nothing when it says "none"."""
    who = extract(text).get("forecaster")
    said = who.get("notes") if isinstance(who, dict) else None
    said = "" if said is None else said if isinstance(said, str) else json.dumps(said)
    return "" if said.strip().rstrip(".").lower() in NO_NOTE else said.strip()


def grade(record: dict, context: dict) -> tuple[dict, list[dict]]:
    """One attempt's row, and its answer rows when it passes."""
    state, problem, said, rows = "none", record["problem"], "", []
    if record["state"] == "cut":
        state = "failed"
    elif record["state"] == "answer":
        want = MODELS[context["model"]]["id"]
        keys = KEYS if context["cell"] == "all" else (context["cell"],)
        try:
            if not re.fullmatch(re.escape(want) + r"(-\d{4}-?\d{2}-?\d{2})?", record["served"]):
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
        "input_tokens": record["input"],
        "output_tokens": record["output"],
        "reasoning_tokens": record["reasoning"],
    }
    return attempt, rows


def rebuild() -> None:
    """Write both output tables from the raw lines of every collected batch, in the order they were sent."""
    if not _ledger().exists():
        return  # a copy of the repository without the study's private store keeps the tables it came with
    design, tried, values = contexts(), [], []
    for b in sent():
        if b["batch"] is None or not _raw(b["batch"]).exists():
            continue
        read = providers.READ[MODELS[b["model"]]["provider"]]
        records = [read(json.loads(x)) for x in _raw(b["batch"]).read_text().splitlines()]
        by_context = {r["context"]: r for r in records}
        if len(by_context) != len(records) or not set(by_context) <= set(b["contexts"]):
            raise SystemExit(f"{b['batch']}: its results do not match the contexts sent")
        for cid in b["contexts"]:
            missing = providers.record(cid, "none", problem="the provider returned no line")
            attempt, rows = grade(by_context.get(cid, missing), design[cid])
            tried.append({**attempt, "batch": b["batch"]})
            values += rows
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
            lines = api.fetch(b["batch"])
            if lines is None:
                said.append(f"{model}: {b['batch']} still runs")
                continue
            _write(_raw(b["batch"]), "".join(json.dumps(x) + "\n" for x in lines))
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
            n = len([a for a in rows if int(a["output_tokens"])]) or 1
            mean = lambda k: sum(int(a[k]) for a in rows) / n  # noqa: E731
            out.append(f"  tokens a reply: {mean('input_tokens'):,.0f} in, {mean('output_tokens'):,.0f} out, {mean('reasoning_tokens'):,.0f} of them reasoning")
        out += [f"  {n} x {p}" for p, n in problems.most_common()]
    return out

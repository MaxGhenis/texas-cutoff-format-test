"""Send contexts as batches, collect their answers, and keep the record of both.

One rule runs through this file: a context goes out again only on clear evidence about its last attempt. Either
a reply came back and failed, or the provider says that it made none. Anything else is *held*: it counts at the
most it could have cost, and it stays back until a person gives the result up as *lost*.

- `PRIVATE/batches.jsonl` is the record. Each send gets one line before it goes out (its contexts), one after
  (the provider's id for the batch) and one when we take its results (their SHA-256). A send with no id broke off
  half way, and nothing else goes out until a person checks the provider's list of batches and adds the line by
  hand: {"send": 3, "batch": "<its id>"}, or "none" when no batch exists. A person may also write
  {"send": 3, "resend": ["<context>"], "why": "..."} to give held results up as lost, so that their contexts go
  out again. OPERATING.md says when to write each, and what else to do when something breaks.
- `PRIVATE/raw/` keeps every download under the start of its own SHA-256, so that none replaces another. Each holds
  the provider's own counts on its first line, then its result lines as they came. We save it before we read it.
- `outputs/record.jsonl` is a copy of the record, made after each new line and so before each batch goes out.
  `outputs/batches.csv` holds one row for each send, `outputs/attempts.csv` one for each context in each collected
  batch, and `outputs/answers.csv` the numbers of each passed answer. `send` and `collect` first rewrite all four
  from the private files, so a crash between two writes mends itself. Both stop when the record no longer starts
  with its copy, or when a download that the record names is missing or has changed.

One `send` or `collect` runs at a time. `send` stays under its dollar cap even if every reply it has out, and
every one it adds, runs to the output limit; what does not fit waits for the next send. A context is open until
one answer passes or three fail. An attempt with no reply counts as neither. Nothing here prints a forecast.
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
from functools import lru_cache

from . import paths, providers, registration
from .answer import AnswerError, extract, forecasts
from .design import MAX_FAILED, MAX_OUTPUT_TOKENS, MODELS
from .jump import KEYS, answer_value

BATCHES = ("send", "model", "at", "contexts", "intent", "batch", "raw", "dollars")
ATTEMPTS = ("context", "batch", "state", "problem", "note", "served", *(f"{k}_tokens" for k in providers.TOKENS))
ANSWERS = ("context", "question", "cell", "value", "raw")
FRAMING = 1000  # tokens: more than a provider adds around one message
NO_BATCH = "none"  # a broken send that a person found to have made no batch
FIRST_BATCH_PASS = 12  # of 14, at least one of them from the grid arm
NO_NOTE = ("", "none")  # notes that say nothing, in lower case and without a full stop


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


@lru_cache(maxsize=8)
def _read_once(path, changed: int) -> tuple[dict, ...]:
    return tuple(_rows(path))


def _design(name: str) -> tuple[dict, ...]:
    """A design table, read again only when its file changes."""
    path = paths.DESIGN / name
    return _read_once(path, path.stat().st_mtime_ns)


def contexts() -> dict[str, dict]:
    return {r["context"]: r for r in _design("contexts.csv")}


def attempts() -> list[dict]:
    return _rows(paths.OUTPUTS / "attempts.csv")


def answers() -> list[dict]:
    return _rows(paths.OUTPUTS / "answers.csv")


def contexts_of(rows: list[dict], *states: str) -> set[str]:
    return {a["context"] for a in rows if a["state"] in states}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _ledger():
    return paths.PRIVATE / "batches.jsonl"


def _raw(batch: str, digest: str):
    return paths.PRIVATE / "raw" / f"{batch}.{digest[:12]}.jsonl"


def _text(path) -> str:
    return path.read_text() if path.exists() else ""


def ledger(text: str | None = None) -> list[dict]:
    """Every send in the record, or in this text of it: {"send", "model", "at", "contexts", "batch", "raw", "resend"}.
    "batch" is None after a broken send, and "raw" until we take the results."""
    out: dict[int, dict] = {}
    for i, line in enumerate((_text(_ledger()) if text is None else text).splitlines(), 1):
        try:
            d = json.loads(line)
        except ValueError:
            raise SystemExit(f"line {i} of {_ledger()} is broken: see OPERATING.md") from None
        mine = out.get(d["send"])
        if "contexts" in d:
            if mine:
                raise SystemExit("the record of batches names a send twice")
            out[d["send"]] = {**d, "batch": None, "raw": None, "resend": []}
        elif not mine:
            raise SystemExit("the record of batches has a line for a send it does not hold")
        elif "batch" in d:
            if mine["batch"]:
                raise SystemExit("the record of batches gives a send a second batch")
            if d["batch"] != NO_BATCH and d["batch"] in {b["batch"] for b in out.values()}:
                raise SystemExit("the record of batches names a batch twice")
            mine["batch"] = d["batch"]
        elif "raw" in d:
            if mine["raw"]:
                raise SystemExit("the record of batches takes a batch's results twice")
            mine["raw"] = d["raw"]
        else:
            if not set(d["resend"]) <= set(mine["contexts"]):
                raise SystemExit("the record of batches sends a context again that its send does not hold")
            mine["resend"] += d["resend"]
    return list(out.values())


def sent() -> list[dict]:
    """Every send that made a batch, or may have."""
    return [b for b in ledger() if b["batch"] != NO_BATCH]


def waiting() -> list[dict]:
    """The sends whose results we have not taken."""
    return [b for b in sent() if not b["raw"]]


def _log(record: dict) -> None:
    text = _own_store()  # the record may have gone since this command began
    with _ledger().open("a") as f:
        f.write(("\n" if text and not text.endswith("\n") else "") + json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _row(b: dict) -> dict:
    """A send's row in outputs/batches.csv, less its cost."""
    intent = sha(json.dumps([b["model"], b["contexts"]]))
    return {"send": str(b["send"]), "model": b["model"], "at": b["at"], "contexts": str(len(b["contexts"])), "intent": intent, "batch": b["batch"] or "", "raw": b["raw"] or ""}


def _own_store() -> str:
    """The record's text, or stop unless it still starts with its copy in outputs/ and every download it names is here
    unchanged."""
    text = _text(_ledger())
    if not text.startswith(_text(paths.OUTPUTS / "record.jsonl")):
        raise SystemExit(f"{_ledger()} does not hold all of outputs/record.jsonl: this is not the study's own store, or not all of it")
    for b in ledger(text):
        path = _raw(b["batch"], b["raw"]) if b["raw"] else None
        if path and not (path.exists() and sha(path.read_text()) == b["raw"]):
            raise SystemExit(f"{path} is missing or has changed: put back the file whose SHA-256 is {b['raw']}")
    return text


@contextmanager
def alone():
    """Hold the study's lock, in this checkout and in the private store, with the output tables up to date, or stop."""
    held = []
    try:
        for folder in (paths.OUTPUTS, paths.PRIVATE):
            folder.mkdir(parents=True, exist_ok=True)
            held.append((folder / ".lock").open("w"))
            try:
                fcntl.flock(held[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("another send or collect is running") from None
        rebuild()
        yield
    finally:
        for f in held:
            f.close()


def unclosed(model: str | None = None) -> list[dict]:
    """The contexts with no passed answer and fewer than three failed ones."""
    rows = attempts()
    passed, failed = contexts_of(rows, "passed"), Counter(a["context"] for a in rows if a["state"] == "failed")
    return [c for cid, c in contexts().items() if model in (None, c["model"]) and cid not in passed and failed[cid] < MAX_FAILED]


def open_contexts(model: str) -> list[dict]:
    """The contexts that may go out now: unclosed, in no batch that is out, and not held."""
    busy = {c for b in waiting() for c in b["contexts"]} | contexts_of(attempts(), "held")
    return [c for c in unclosed(model) if c["context"] not in busy]


def ceiling(context: dict) -> float:
    """The most one context can cost: a token for every byte of its prompt, and a reply that runs to the limit."""
    size = next(int(r["bytes"]) for r in _design("prompts.csv") if r["prompt"] == context["prompt"])
    tokens = size + FRAMING
    return providers.cost(context["model"], tokens, MAX_OUTPUT_TOKENS, written=tokens)


def _dollars(b: dict, facts: dict, tried: list[dict]) -> float:
    """What a collected batch cost: the sum over its attempts, each at its ceiling when we lack its token counts, or
    the price of the whole batch's tokens as the provider counts them, if that is more."""
    design, total = contexts(), 0.0
    for a in tried:
        used = [a[f"{k}_tokens"] for k in ("input", "output", "cached", "written")]
        total += ceiling(design[a["context"]]) if used[0] is None else providers.cost(b["model"], *used)
    if not facts.get("usage"):
        return total
    read, made, _, cached, _ = providers.openai_tokens(facts["usage"])
    if read is None:  # a count for the batch that we cannot use
        return max(total, sum(ceiling(design[a["context"]]) for a in tried))
    return max(total, providers.cost(b["model"], read, made, cached))


def spent(model: str) -> float:
    return sum(float(r["dollars"]) for r in _rows(paths.OUTPUTS / "batches.csv") if r["model"] == model and r["dollars"])


def prompt_text(prompt: str, digest: str) -> str:
    text = (paths.PRIVATE / "prompts" / f"{prompt}.md").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"prompt {prompt} differs from design/prompts.csv")
    return text


def choose(model: str) -> list[dict]:
    """What may go out next: the first 14 contexts until each has come back with an answer, then, if 12 of them
    passed and one of those is a grid answer, every other open context."""
    first = {cid: c for cid, c in contexts().items() if c["model"] == model and c["batch"] == "first"}
    back = contexts_of(attempts(), "passed", "failed")
    opened = open_contexts(model)
    if not set(first) <= back:
        return [c for c in opened if c["context"] in set(first) - back]
    passed = contexts_of(attempts(), "passed") & set(first)
    grid = sum(first[c]["arm"] == "grid" for c in passed)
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
        digests = {r["prompt"]: r["sha256"] for r in _design("prompts.csv")}
        lines = [providers.request(model, c["context"], prompt_text(c["prompt"], digests[c["prompt"]])) for c in chosen]
        api = api or providers.client(model)
        try:
            found = api.organization()
        except Exception as e:
            raise SystemExit(f"{model}: the provider did not say whose key this is ({type(e).__name__} {getattr(e, 'status_code', '')})") from None
        if not found or found != organization:
            raise SystemExit(f"{model}: the key belongs to organization {found!r}, not {organization!r}")
        n = len(ledger()) + 1
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _log({"send": n, "model": model, "at": now, "contexts": [c["context"] for c in chosen]})
        rebuild()
        _own_store()  # the record and its copy both hold this send before it goes out
        try:
            batch = api.send(lines)
        except Exception as e:
            raise SystemExit(f"{model}: the send broke off ({type(e).__name__} {getattr(e, 'status_code', '')}): see OPERATING.md") from None
        _log({"send": n, "batch": batch})
        rebuild()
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
    state, problem, said, rows = record["state"], record["problem"], "", []
    if state == "cut":
        state = "failed"
    elif state == "answer":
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
    attempt = {"context": context["context"], "state": state, "problem": problem, "note": said, "served": record["served"]}
    return attempt | {f"{k}_tokens": record[k] for k in providers.TOKENS}, rows


def _read(b: dict, line) -> dict | None:
    """A result line as a plain record, or None when it has a form we cannot read."""
    try:
        return providers.READ[MODELS[b["model"]]["provider"]](line)
    except providers.UNREADABLE:
        return None


def trouble(b: dict, facts: dict, lines: list) -> str:
    """Why we should not take a finished batch's results yet, or nothing."""
    if not all(type(facts[k]) is int for k in ("made", "failed")):
        return "the provider gives no count of its replies and errors"
    if facts["replies"] != facts["made"] or facts["errors"] < facts["failed"]:
        return f"the download holds {facts['replies']} replies and {facts['errors']} errors, and the provider counts {facts['made']} and {facts['failed']}"
    if not facts["ran"]:
        return ""
    records = [_read(b, x) for x in lines]
    if None in records:
        return f"{records.count(None)} of its result lines have a form we cannot read"
    if sorted(r["context"] for r in records) != sorted(b["contexts"]):
        return "its results do not match the contexts sent"
    return ""


def graded(b: dict, facts: dict, lines: list) -> list[tuple[dict, list[dict]]]:
    """Each sent context's attempt and answers. A context without exactly one line that we can read is held, or lost
    once a person has given it up."""
    design, out, records = contexts(), [], [r for r in (_read(b, x) for x in lines) if r]
    for cid in b["contexts"]:
        mine = [r for r in records if r["context"] == cid]
        if not facts["ran"]:
            record = providers.record(cid, "none", problem="the provider refused the whole batch")
        elif len(mine) == 1:
            record = mine[0]
        else:
            state = "lost" if cid in b["resend"] else "held"
            record = providers.record(cid, state, problem="no single result line that we can read", tokens=(None,) * 5)
        out.append(grade(record, design[cid]))
    return out


def _taken(b: dict) -> tuple[dict, list]:
    """The provider's counts and the result lines of a batch whose results we took."""
    facts, *lines = map(json.loads, _raw(b["batch"], b["raw"]).read_text().splitlines())
    return facts, lines


def rebuild() -> None:
    """Write the record's copy and the output tables from one reading of the record, each batch in the order it was
    sent."""
    text, listed, tried, values = _own_store(), [], [], []
    for b in ledger(text):
        row = _row(b) | {"dollars": ""}
        if b["raw"]:
            facts, lines = _taken(b)
            got = graded(b, facts, lines)
            row["dollars"] = f"{_dollars(b, facts, [a for a, _ in got]):.8f}"
            tried += [{**a, "batch": b["batch"]} for a, _ in got]
            values += [r for _, rows in got for r in rows]
        listed.append(row)
    _write(paths.OUTPUTS / "record.jsonl", text)
    _write(paths.OUTPUTS / "batches.csv", _csv(BATCHES, listed))
    _write(paths.OUTPUTS / "answers.csv", _csv(ANSWERS, values))
    _write(paths.OUTPUTS / "attempts.csv", _csv(ATTEMPTS, tried))


def notes() -> dict[str, str]:
    """{context: its note} for the passed answers that say something there, once every context is closed."""
    registration.check()
    if unclosed() or waiting():
        raise SystemExit("contexts are still open: read the notes when none is")
    _own_store()  # without the replies there are no notes to read
    want = {(a["batch"], a["context"]) for a in attempts() if a["note"] == "some"}
    records = ((b["batch"], _read(b, x)) for b in sent() for x in _taken(b)[1])
    out = {r["context"]: note(r["text"]) for batch, r in records if r and (batch, r["context"]) in want}
    if set(out) != {c for _, c in want} or not all(out.values()):
        raise SystemExit("outputs/attempts.csv marks notes that the replies do not hold")
    return out


def collect(model: str, accept: str | None = None, api=None) -> list[str]:
    """Take the results of a model's finished batches. A batch whose results do not add up waits, and the next one
    comes in. `accept` names one such batch: we take what we can read of it and hold the rest."""
    said = []
    with alone():
        mine = [b for b in waiting() if b["model"] == model and b["batch"]]
        if accept and accept not in {b["batch"] for b in mine}:
            raise SystemExit(f"{model}: no batch {accept} is waiting")
        api = api or (providers.client(model) if mine else None)
        for b in mine:
            # An error's own words could quote a reply, so we print only its kind.
            try:
                got = api.fetch(b["batch"])
                if got is None:
                    said.append(f"{model}: {b['batch']} still runs")
                    continue
                facts, lines = got["facts"], got["lines"]
                text = "".join(json.dumps(x) + "\n" for x in (facts, *lines))
                _write(_raw(b["batch"], sha(text)), text)
                why = trouble(b, facts, lines)
                _dollars(b, facts, [a for a, _ in graded(b, facts, lines)])  # the tables must be able to hold it
            except Exception as e:
                said.append(f"{model}: {b['batch']} waits, and nothing of it is taken: reading it broke off ({type(e).__name__})")
                continue
            if why and b["batch"] != accept:
                said.append(f"{model}: {b['batch']} waits, and nothing of it is taken: {why}")
                continue
            _log({"send": b["send"], "raw": sha(text)})
            rebuild()
            states = Counter(a["state"] for a in attempts() if a["batch"] == b["batch"])
            said.append(f"{model}: {b['batch']} came back with " + ", ".join(f"{n} {s}" for s, n in states.items()))
    return said


def status() -> list[str]:
    out = []
    for model in MODELS:
        mine = {cid for cid, c in contexts().items() if c["model"] == model}
        rows = [a for a in attempts() if a["context"] in mine]
        flying = sum(len(b["contexts"]) for b in waiting() if b["model"] == model)
        out.append(
            f"{model}: {len(contexts_of(rows, 'passed'))} of {len(mine)} passed, {flying} out, {len(open_contexts(model))} open, "
            f"{len(contexts_of(rows, 'held'))} held, {len(contexts_of(rows, 'lost'))} lost, ${spent(model):.2f} spent"
        )
        told = [a for a in rows if int(a["output_tokens"] or 0)]
        if told:
            mean = lambda k: sum(int(a[k]) for a in told) / len(told)  # noqa: E731
            out.append(f"  tokens a reply: {mean('input_tokens'):,.0f} in, {mean('output_tokens'):,.0f} out, {mean('reasoning_tokens'):,.0f} of them reported as reasoning")
        problems = Counter(a["problem"] for a in rows if a["state"] != "passed")
        out += [f"  {n} x {p}" for p, n in problems.most_common()]
    return out

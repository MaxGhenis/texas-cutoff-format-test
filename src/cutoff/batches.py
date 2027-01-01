"""Send contexts as batches, collect their answers, and keep the record of both.

- `PRIVATE/batches.jsonl` gets one line before a batch goes out (its contexts) and one after (the
  provider's id for it). A line with no id after it means a send broke off half way, and nothing else goes
  out until a person checks the provider's list of batches.
- `PRIVATE/raw/<batch>.jsonl` keeps the provider's result lines as they came. Its file marks a batch collected.
- `outputs/attempts.csv` holds one row for each context in each collected batch, and `outputs/answers.csv` the
  numbers of each passed answer. `collect` rewrites both from the raw lines every time, so neither can drift.

A context is open until one answer passes or three fail. An attempt that brings back no reply counts as
neither, and the context goes out again. Nothing here prints a forecast.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import datetime, timezone

from . import paths, providers
from .answer import AnswerError, forecasts
from .design import MAX_FAILED, MODELS
from .jump import KEYS, answer_value

ATTEMPTS = ("context", "batch", "state", "problem", "served", "input_tokens", "output_tokens", "reasoning_tokens")
ANSWERS = ("context", "question", "cell", "value", "raw")
CHARS_PER_TOKEN = 3.0  # cautious: English text runs to about 4
FIRST_OUTPUT_GUESS = 15_000  # tokens an answer, until the first batch measures it
FIRST_BATCH_PASS = 12  # of 14


def _rows(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _write(path, text: str) -> None:
    """Write a whole file or nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text)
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


def sent() -> list[dict]:
    """Every batch sent: {"send", "model", "contexts", "batch"}, where "batch" is None after a broken send."""
    path = paths.PRIVATE / "batches.jsonl"
    out: dict[int, dict] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        d = json.loads(line)
        if "contexts" in d:
            out[d["send"]] = {**d, "batch": None}
        else:
            out[d["send"]]["batch"] = d["batch"]
    return list(out.values())


def _log(record: dict) -> None:
    path = paths.PRIVATE / "batches.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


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


def estimate(model: str, chosen: list[dict]) -> float:
    """What these contexts should cost: their prompts' length, and the mean output measured so far in each arm."""
    design, seen = contexts(), {}
    for a in attempts():
        c = design[a["context"]]
        if c["model"] == model and int(a["output_tokens"]):
            seen.setdefault(c["arm"], []).append(int(a["output_tokens"]))
    chars = {r["prompt"]: int(r["chars"]) for r in _rows(paths.DESIGN / "prompts.csv")}
    out = {arm: sum(v) / len(v) for arm, v in seen.items()}
    return sum(
        providers.cost(model, chars[c["prompt"]] / CHARS_PER_TOKEN, out.get(c["arm"], FIRST_OUTPUT_GUESS))
        for c in chosen
    )


def check_registration() -> None:
    """Every registered file must match the stamped list, and the list must have its proof."""
    sums, proof = paths.PREREG / "SHA256SUMS", paths.PREREG / "SHA256SUMS.ots"
    if not sums.exists() or not proof.exists():
        raise SystemExit("the design is not registered: prereg/SHA256SUMS or its .ots proof is missing")
    for line in sums.read_text().splitlines():
        digest, name = line.split(None, 1)
        path = paths.ROOT / name
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} differs from the registered file")


def prompt_text(prompt: str, digest: str) -> str:
    text = (paths.PRIVATE / "prompts" / f"{prompt}.md").read_text()
    if hashlib.sha256(text.encode()).hexdigest() != digest:
        raise SystemExit(f"prompt {prompt} differs from design/prompts.csv")
    return text


def choose(model: str, limit: int | None = None) -> list[dict]:
    """What goes out next: the first batch until it has come back with 12 of 14 answers passed, then the rest."""
    mine = [c for c in contexts().values() if c["model"] == model]
    first = {c["context"] for c in mine if c["batch"] == "first"}
    back = {a["context"] for a in attempts() if a["state"] != "none"}
    opened = open_contexts(model)
    if not first <= back:
        return [c for c in opened if c["context"] in first - back][:limit]
    passed = first & {a["context"] for a in attempts() if a["state"] == "passed"}
    if len(passed) < FIRST_BATCH_PASS:
        raise SystemExit(f"{model}: {len(passed)} of {len(first)} first answers passed; find out why before more go out")
    return opened[:limit]


def send(model: str, cap: float, organization: str, limit: int | None = None, api=None) -> str:
    check_registration()
    if any(b["batch"] is None for b in sent()):
        raise SystemExit("a send broke off half way: check the provider's list of batches first")
    chosen = choose(model, limit)
    if not chosen:
        return f"{model}: nothing to send"
    provider, design = MODELS[model]["provider"], contexts()
    total = estimate(model, chosen) + sum(spent(m) for m in MODELS if MODELS[m]["provider"] == provider)
    total += sum(
        estimate(b["model"], [design[c] for c in b["contexts"]])
        for b in waiting()
        if MODELS[b["model"]]["provider"] == provider
    )
    if total > cap:
        raise SystemExit(f"{provider}: ${total:.2f} in all would pass the ${cap:.2f} cap")
    digests = {r["prompt"]: r["sha256"] for r in _rows(paths.DESIGN / "prompts.csv")}
    lines = [
        providers.request(model, c["context"], prompt_text(c["prompt"], digests[c["prompt"]])) for c in chosen
    ]
    api = api or providers.client(model)
    found = api.organization()
    if found != organization:
        raise SystemExit(f"{model}: the key belongs to organization {found!r}, not {organization!r}")
    n = len(sent()) + 1
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _log({"send": n, "model": model, "at": now, "contexts": [c["context"] for c in chosen]})
    batch = api.send(lines)
    _log({"send": n, "batch": batch})
    return f"{model}: sent {len(chosen)} contexts; {provider} comes to about ${total:.2f} of ${cap:.2f}"


def grade(record: dict, context: dict) -> tuple[dict, list[dict]]:
    """One attempt's row, and its answer rows when it passes."""
    state, problem, rows = "none", record["problem"], []
    if record["state"] == "cut":
        state = "failed"
    elif record["state"] == "answer":
        want = MODELS[context["model"]]["id"]
        keys = KEYS if context["cell"] == "all" else (context["cell"],)
        try:
            if not re.fullmatch(re.escape(want) + r"(-\d{4}-?\d{2}-?\d{2})?", record["served"]):
                raise AnswerError("another model served the reply")
            values = forecasts(record["text"], keys)
            state = "passed"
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
        "served": record["served"],
        "input_tokens": record["input"],
        "output_tokens": record["output"],
        "reasoning_tokens": record["reasoning"],
    }
    return attempt, rows


def rebuild() -> None:
    """Write both output tables from the raw lines of every collected batch, in the order they were sent."""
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


def collect(model: str, api=None) -> list[str]:
    said = []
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

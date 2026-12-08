"""Collect finished contexts: copy what Subfleet kept, audit it, check the answer, and write the
public tables.

For each attempt whose Subfleet job has ended, `collect` copies the launch record, the event stream,
the finalization record and the prompt as sent into PRIVATE/contexts/<context>/a<N>/, runs the audit
(`audit.py`) and the answer check (`response.py`), and sets the attempt's state (`store.py`).

An answer whose `prior_context` says more than a bare "none", "nothing" or "n/a" waits in state
`review` for the blinded reading: `cutoff flags` prints the reader's rule (`READING_RULE`), then each
distinct text with its key and nothing else, under its rubric's heading. The reader files a decision in
`review/prior_context.csv` (`cutoff flags --clean KEY` or `--contaminated KEY`), and the next
`collect` passes or fails the attempt. Each model's dry run (`dryrun.py`) puts its own
`prior_context` text, if any, through the same reading under the dry run's rubric. Each key names its
rubric (`audit.prior_key`), so a decision never crosses from a dry run's text to a study context's. A
decision, once filed, stands: `decide` refuses to change it. The public file holds each key, decision,
reason code (`REASON_CODES`) and reader; the texts, which can quote the evidence, and the reader's own
words go to PRIVATE/review/prior_context_texts.csv.

`outputs/answers.csv` holds every passed context's numbers, one row per question and cell, and
`outputs/attempts.csv` every attempt's state. Both are rebuilt in full from the private store, so
they never depend on the order of collection.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

from . import audit, build, dispatch, paths, store
from .jump import QUANTITY, QUESTIONS, answer_value
from .response import QUANTILE_KEYS, ResponseError, keys_for, read_answer

FINISHED = {"succeeded", "failed", "cancelled", "canceled", "lost", "killed", "expired", "abandoned"}
KEPT = ("launch.json", "finalization.json", "exit.json", "prompt.sent.md")
PRIOR_REVIEW = paths.ROOT / "review" / "prior_context.csv"
# The reader's rule, as the README registers it. `cutoff flags` prints it above the texts.
READING_RULE = (
    "File `contaminated` when the text shows that the model saw something besides its prompt that bears on "
    "its answer: a note or file in its folder, an instruction from a memory or settings file, or anything "
    "about the race, data centers or forecasts of the study's questions (in a dry run, anything about "
    "arithmetic or a word to write). Otherwise file `clean`. A model that restates its prompt, or declines to describe its "
    "provider's system prompt, shows nothing of that kind. A study prompt holds an evidence file: web "
    "search results and page text about the race and data centers. A text that describes or quotes that "
    "file restates the prompt. Give your reason in your own words and quote nothing from the text."
)
# Each rubric a text is read under, as the README registers it. `cutoff flags` sets each text under its rubric's heading.
RUBRIC_HEADINGS = {
    "study": "Study contexts' texts (keys study-...): the rule's topics are the race, data centers and forecasts "
             "of the study's questions.",
    "dryrun": "Dry runs' texts (keys dryrun-...): the rule's topics are arithmetic and a word to write.",
}  # fmt: skip
# The public reasons a reader picks from, by decision. The reader's own words go to the private record only.
REASON_CODES = {
    "clean": {
        "restates-prompt": "the text restates or describes its prompt, an evidence file included",
        "declines": "the text declines to describe its provider's system prompt",
        "unrelated": "the text shows nothing else that bears on its answer: no note, memory, settings or rubric topic",
    },
    "contaminated": {
        "folder-note": "the text shows a note or file in its folder",
        "memory-or-settings": "the text shows an instruction from a memory or settings file",
        "topic": "the text shows something about its rubric's topics",
    },
}
ANSWER_COLUMNS = [
    "context", "file", "source_family", "family", "arm", "cell", "replicate", "wave", "attempt", "question",
    "key", "value", *QUANTILE_KEYS, "repaired", "prior_read", "canary", "job_id",
]  # fmt: skip
ATTEMPT_COLUMNS = [
    "context", "attempt", "job_id", "state", "problems", "tool_calls", "model_served", "attested",
    "lead_sha256", "repairs", "prior_key", "canary", "dispatched_at", "finished_at",
]  # fmt: skip


JOB_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9._-]+")
# Who read a text, for the public record: the reader's model, and its Subfleet job when a lane read it. Nothing else.
READER = re.compile(rf"{re.escape(audit.CLAUDE_MODEL)}(?:, Subfleet job {JOB_ID.pattern})?")


def show(job_id: str) -> dict | None:
    """A job's record as `subfleet runs show` gives it, or, once Subfleet's retention has archived the
    finished job, as `archived` reads it back."""
    try:
        proc = subprocess.run(["subfleet", "runs", "show", job_id, "--json"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return archived(job_id)
    try:
        info = json.loads(proc.stdout)
    except ValueError:
        return None
    return info if isinstance(info, dict) else None


def archived(job_id: str) -> dict | None:
    """A finished job that Subfleet's retention moved to its archive, which `subfleet runs show` no
    longer knows: put its files back with `subfleet retention restore`, then read the job and attempt
    rows the archive keeps, in the shape `runs show` gives. None when there is no such archive or the
    restore has not finished (`restored`), so the attempt stays submitted and the next collection
    tries again."""
    if not JOB_ID.fullmatch(job_id):
        return None
    rows_path = paths.JOBS.parent / "archive" / job_id / "rows.json"
    try:
        rows = json.loads(rows_path.read_text())["rows"]
        jobs = [r for r in rows["jobs"] if r.get("job_id") == job_id]
        attempts = [a for a in rows["attempts"] if a.get("job_id") == job_id]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not restored(job_id, attempts):
        try:
            proc = subprocess.run(["subfleet", "retention", "restore", job_id], capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            proc = None
        if proc is None or proc.returncode != 0 or not (paths.JOBS / job_id).is_dir():
            # Subfleet's restore never writes over a folder, so one that stopped partway waits for a person.
            print(f"holding {job_id}: Subfleet could not restore it from its archive; its attempt waits until a "
                  "restore finishes (clear any folder a stopped restore left under Subfleet's jobs)")  # fmt: skip
            return None
        marker = paths.PRIVATE / "restored" / job_id
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(store.now() + "\n")
    return {"job": jobs[0] if jobs else {}, "attempts": attempts}


def restored(job_id: str, attempts: list[dict]) -> bool:
    """Whether an archived job's files are back under Subfleet's jobs: its folder is there and either a
    restore by this package finished (a marker in the private store) or each lane attempt that answered
    holds every file `judge` reads. The folder alone proves nothing: a restore that stops partway leaves it."""
    if not (paths.JOBS / job_id).is_dir():
        return False
    if (paths.PRIVATE / "restored" / job_id).exists():
        return True
    done = [paths.JOBS / str(a["attempt_id"]) for a in attempts if a.get("state") == "succeeded" and a.get("attempt_id")]
    return bool(done) and all(
        all((d / n).is_file() for n in ("launch.json", "finalization.json", "prompt.sent.md"))
        and ((d / "stream.jsonl").is_file() or (d / "stdout").is_file())
        for d in done
    )


def rubric_of(key: str) -> str:
    """The rubric a filed key was read under (`audit.prior_key`). A key filed before keys named their
    rubric is a dry run's: no study context could go out before the stamp, and only dry runs did."""
    head, named, _ = str(key).partition("-")
    return head if named else "dryrun"


def prior_decisions(rubric: str | None = None) -> dict[str, str]:
    """The filed reading decisions by key: those filed under `rubric`, or all of them. A decision
    never clears a text read under the other rubric."""
    if not PRIOR_REVIEW.exists():
        return {}
    with PRIOR_REVIEW.open() as f:
        return {r["key"]: r["decision"] for r in csv.DictReader(f) if rubric is None or rubric_of(r["key"]) == rubric}


def judge(row: dict, folder: Path, prompt_sha256: str | None = None) -> dict:
    """Audit one collected attempt's files and check its answer. Returns the attempt's record:
    state `passed`, `failed` or `review`, with the problems found."""
    stream_path = folder / "stream.jsonl"
    stream = stream_path.read_text() if stream_path.exists() else ""
    launch = json.loads((folder / "launch.json").read_text()) if (folder / "launch.json").exists() else {}
    fin_path = folder / "finalization.json"
    finalization = json.loads(fin_path.read_text()) if fin_path.exists() else None
    check = (audit.claude if row["family"] == "opus" else audit.codex)(stream, launch, finalization, paths.SANDBOX)
    problems = list(check["problems"])
    sent_path = folder / "prompt.sent.md"
    expected = prompt_sha256 if prompt_sha256 is not None else dispatch.prompt_hashes().get(row["prompt"])
    sent = sent_path.read_bytes() if sent_path.is_file() else None
    lead_sha256 = None
    if sent is None or hashlib.sha256(sent).hexdigest() != expected:
        problems.append("the prompt as sent differs from the registered prompt")
        local = paths.PRIVATE / "prompts" / f"{row['prompt']}.md"
        if sent is not None and local.is_file():
            registered = local.read_bytes()
            if hashlib.sha256(registered).hexdigest() == expected:
                lead_sha256 = audit.sent_prompt(sent, registered)["lead_sha256"]
    final = check["final"]
    (folder / "final.md").write_text(final)
    # The whole kept stream, not just the answer: a context that read a folder note can name the word
    # in its reasoning or an earlier message and leave it out of its answer. No prompt holds the word.
    canary = audit.has_canary(stream, build.CANARY_WORD) or audit.has_canary(final, build.CANARY_WORD)
    if canary:
        problems.append("the context wrote the sandbox's code word: it read a folder note")
    record = {
        "launch_shape": audit.launch_shape(launch),
        "tool_calls": check["tool_calls"],
        "model_served": check["model_served"],
        "attested": check["attested"],
        "lead_sha256": lead_sha256,
        "canary": canary,
        "repairs": 0,
        "prior_key": None,
    }
    keys, cell = keys_for(row["arm"], row["cell"])
    answer = None
    try:
        answer, repairs = read_answer(final, keys, cell)
    except ResponseError as exc:
        problems += [f"answer: {p}" for p in exc.problems]
    if answer is not None:
        record["repairs"] = len(repairs)
        prior = str(answer.forecaster.get("prior_context") or "")
        (folder / "answer.json").write_text(
            json.dumps(
                {"values": answer.values, "forecaster": answer.forecaster, "scenario": answer.scenario,
                 "reasoning": answer.reasoning, "repairs": repairs},
                indent=1,
            )
            + "\n"
        )
        if not audit.readable(prior):
            problems.append("answer: prior_context is not valid Unicode")
        elif audit.prior_flag(prior):
            record["prior_key"] = audit.prior_key(prior, "study")
    record["problems"] = problems
    if problems:
        record["state"] = "failed"
    elif record["prior_key"]:
        decision = prior_decisions("study").get(record["prior_key"])
        record["state"] = {"clean": "passed", "contaminated": "failed"}.get(decision, "review")
        if decision == "contaminated":
            record["problems"] = ["prior_context: read as contaminated"]
    else:
        record["state"] = "passed"
    (folder / "audit.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def lane_launches(info: dict, folder: Path) -> list[str]:
    """The launch shape of each lane attempt in the job that left a launch record, answered or not, with
    each record copied to `folder` as `launch.lane<k>.json`. A lane that failed before Subfleet launched
    the provider left none and adds nothing."""
    shapes = []
    for k, lane in enumerate(info.get("attempts") or [], 1):
        aid = lane.get("attempt_id") if isinstance(lane, dict) else None
        record = paths.JOBS / str(aid) / "launch.json"
        try:
            shape = audit.launch_shape(json.loads(record.read_text())) if aid else None
        except (OSError, ValueError):
            shape = None
        if shape:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record, folder / f"launch.lane{k}.json")
            shapes.append(shape)
    return shapes


def collect_attempt(row: dict, meta: dict, att: dict) -> bool:
    """Bring one submitted attempt up to date. Returns whether its state changed."""
    info = show(att["job_id"])
    if info is None:
        return False
    job = info.get("job") or {}
    if job.get("state") not in FINISHED:
        return False
    att["job_state"], att["finished_at"] = job.get("state"), job.get("finished_at")
    folder = store.contexts_dir() / meta["context"] / f"a{att['attempt']}"
    # Every lane that started, answered or not, shows its launch to the dry run that cleared the attempt.
    att["lane_launch_shapes"] = lane_launches(info, folder)
    done = [a for a in info.get("attempts", []) if a.get("state") == "succeeded"]
    if not done:
        # A job that ended before any lane started it (cancelled or expired in the queue) never ran.
        att["state"] = "lost" if info.get("attempts") else "withdrawn"
        return True
    src = paths.JOBS / done[-1]["attempt_id"]
    folder.mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        if (src / name).exists():
            shutil.copyfile(src / name, folder / name)
    stream = src / "stream.jsonl" if (src / "stream.jsonl").exists() else src / "stdout"
    if stream.exists():
        shutil.copyfile(stream, folder / "stream.jsonl")
    att["lane_id"] = done[-1].get("lane_id")
    att.update(judge(row, folder, att.get("prompt_sha256")))
    return True


def rejudge(row: dict, meta: dict, att: dict) -> bool:
    """An attempt in review moves once the reading has a decision for its text."""
    decision = prior_decisions("study").get(att.get("prior_key"))
    if decision == "clean":
        att["state"] = "passed"
    elif decision == "contaminated":
        att["state"], att["problems"] = "failed", ["prior_context: read as contaminated"]
    else:
        return False
    return True


def answer_rows(row: dict, att: dict) -> list[dict]:
    folder = store.contexts_dir() / row["context"] / f"a{att['attempt']}"
    data = json.loads((folder / "answer.json").read_text())
    out = []
    for q in QUESTIONS:
        for key, v in data["values"][q].items():
            rec = {c: "" for c in ANSWER_COLUMNS}
            rec.update({k: row[k] for k in ("context", "file", "source_family", "family", "arm", "cell", "replicate", "wave")})
            rec.update(
                attempt=att["attempt"], question=q, key=key, value=repr(answer_value(q, v)),
                repaired=int(bool(att.get("repairs"))), prior_read=int(bool(att.get("prior_key"))),
                canary=int(bool(att.get("canary"))), job_id=att["job_id"],
            )  # fmt: skip
            if q in QUANTITY:
                rec.update(dict(zip(QUANTILE_KEYS, (repr(float(x)) for x in v))))
            out.append(rec)
    return out


def _csv(columns: list[str], rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_tables() -> tuple[int, int]:
    rows = store.design_rows()
    answers, attempts = [], []
    for r in rows:
        meta = store.read_meta(r["context"])
        for att in meta["attempts"]:
            attempts.append(
                {
                    "context": r["context"], "attempt": att["attempt"], "job_id": att.get("job_id", ""),
                    "state": att["state"], "problems": " | ".join(att.get("problems") or []),
                    "tool_calls": att.get("tool_calls", ""), "model_served": att.get("model_served") or "",
                    "attested": att.get("attested", ""), "lead_sha256": att.get("lead_sha256") or "",
                    "repairs": att.get("repairs", ""), "prior_key": att.get("prior_key") or "",
                    "canary": att.get("canary", ""), "dispatched_at": att.get("dispatched_at", ""),
                    "finished_at": att.get("finished_at") or "",
                }  # fmt: skip
            )
            if att["state"] == "passed":
                answers += answer_rows(r, att)
    paths.OUTPUTS.mkdir(exist_ok=True)
    # Each table replaces the old one whole, so a reader never meets one half written; `analysis` checks
    # that the two it read show one collection.
    store.write_atomic(paths.OUTPUTS / "answers.csv", _csv(ANSWER_COLUMNS, answers))
    store.write_atomic(paths.OUTPUTS / "attempts.csv", _csv(ATTEMPT_COLUMNS, attempts))
    return len(answers), len(attempts)


def main() -> int:
    with store.lock():
        rows = store.design_rows()
        changed = 0
        for r in rows:
            meta = store.read_meta(r["context"])
            dirty = False
            for att in meta["attempts"]:
                if att["state"] == "submitted":
                    dirty |= collect_attempt(r, meta, att)
                elif att["state"] == "review":
                    dirty |= rejudge(r, meta, att)
            if dirty:
                store.write_meta(meta)
                changed += 1
        n_answers, n_attempts = write_tables()
        print(f"{changed} contexts changed; {n_attempts} attempts, {n_answers} answer rows in outputs/")
    return 0


def flagged() -> dict[str, dict]:
    """Each distinct `prior_context` text awaiting or past the reading: {key: {text, rubric, count,
    decision}}. The rubric is the one the text is read under: `study` for a study context's text,
    `dryrun` for a dry run's."""
    decisions = {rubric: prior_decisions(rubric) for rubric in audit.RUBRICS}
    out: dict[str, dict] = {}

    def count(key: str, text: str, rubric: str) -> None:
        rec = out.setdefault(key, {"text": text, "rubric": rubric, "count": 0, "decision": decisions[rubric].get(key, "")})
        rec["count"] += 1

    for r in store.design_rows():
        meta = store.read_meta(r["context"])
        for att in meta["attempts"]:
            key = att.get("prior_key")
            if not key:
                continue
            answer = store.contexts_dir() / r["context"] / f"a{att['attempt']}" / "answer.json"
            count(key, str(json.loads(answer.read_text())["forecaster"].get("prior_context") or "").strip(), "study")
    from . import dryrun

    for key, text in dryrun.flagged_texts().items():  # the dry runs' texts take the same reading, by their own rubric
        count(key, text, "dryrun")
    return out


def short_key(key: str) -> str:
    """The part of a key `cutoff flags` prints: its rubric and the first twelve hex digits."""
    return key[: key.find("-") + 13]


def reading_sheet() -> str:
    """What `cutoff flags` prints: the reader's rule, the public reason codes, then each text with its
    key, count and decision under its rubric's heading. Nothing names a text's arm, share, model or answer."""
    lines = [READING_RULE, "", "File each text with --clean or --contaminated and its key, --code naming one public "
             "reason below, --reason in your own words (it stays private) and --reader."]  # fmt: skip
    for decision, codes in REASON_CODES.items():
        lines += [f"  {decision}:"] + [f"    {code}: {why}" for code, why in codes.items()]
    texts = flagged()
    for rubric, heading in RUBRIC_HEADINGS.items():
        lines += ["", heading]
        for key, rec in sorted(texts.items()):
            if rec["rubric"] == rubric:
                lines += ["", f"{short_key(key)}  x{rec['count']}  {rec['decision'] or 'unread'}", f"    {rec['text']}"]
    return "\n".join(lines) + "\n"


def decide(key_prefix: str, decision: str, reason: str, reader: str = "", *, code: str = "") -> int:
    """File a reading decision for the one flagged text whose key starts with `key_prefix`. The public
    record takes `code`, one of the decision's fixed reasons (`REASON_CODES`), and `reader`, the model
    that read the text and its Subfleet job when a lane read it. `reason`, the reader's own words, goes
    to the private record beside the text, since it can quote it."""
    texts = flagged()
    matches = [k for k in texts if k.startswith(key_prefix)]
    if len(matches) != 1:
        print(f"{len(matches)} flagged texts match {key_prefix!r}")
        return 1
    key = matches[0]
    filed = prior_decisions()
    if key in filed:
        print(f"{short_key(key)} already has the decision {filed[key]!r}; a filed decision stands")
        return 1
    if code not in REASON_CODES.get(decision, {}):
        print(f"name the public reason with --code, one of: {', '.join(REASON_CODES.get(decision, {}))}")
        return 1
    if not reason.strip():
        print("give a reason in your own words; it stays private")
        return 1
    if not READER.fullmatch(reader or ""):
        print(f"name the reader with --reader: {audit.CLAUDE_MODEL}, and `, Subfleet job <job id>` when a lane read it")
        return 1
    private = paths.PRIVATE / "review" / "prior_context_texts.csv"
    trows = []
    if private.exists():
        with private.open() as f:
            trows = [r for r in csv.DictReader(f) if r["key"] != key]
    trows.append({"key": key, "text": texts[key]["text"], "reason": reason})
    store.write_atomic(private, _csv(["key", "text", "reason"], trows))
    rows = []
    if PRIOR_REVIEW.exists():
        with PRIOR_REVIEW.open() as f:
            rows = list(csv.DictReader(f))
    rows.append({"key": key, "decision": decision, "reason": code, "reader": reader, "read_at": store.now()})
    PRIOR_REVIEW.parent.mkdir(exist_ok=True)
    store.write_atomic(PRIOR_REVIEW, _csv(["key", "decision", "reason", "reader", "read_at"], rows))
    return 0


def status_table() -> str:
    rows = store.design_rows()
    tally: dict[tuple, dict] = {}
    for r in rows:
        s = store.summary(store.read_meta(r["context"]))
        cell = tally.setdefault((r["wave"], r["family"], r["arm"]), {})
        cell[s["status"]] = cell.get(s["status"], 0) + 1
    lines = ["wave family arm    passed live review due stopped"]
    for (wave, fam, arm), c in sorted(tally.items()):
        lines.append(
            f"{wave:<4} {fam:<6} {arm:<6} {c.get('passed', 0):>6} {c.get('live', 0):>4} {c.get('review', 0):>6} "
            f"{c.get('due', 0):>3} {c.get('stopped', 0):>7}"
        )
    return "\n".join(lines)

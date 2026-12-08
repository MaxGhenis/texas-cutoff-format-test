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
decision, once filed, stands: `decide` refuses to change it, and files under the store's lock. The
public file holds each key, decision, reason code (`REASON_CODES`) and reader; the texts, which can
quote the evidence, and the reader's own words go to PRIVATE/review/prior_context_texts.csv. The reading
sheet starts a line of a text only at a line feed, and shows every other control character but the tab, and
U+2028 and U+2029, written out (`_text_lines`).

`outputs/answers.csv` holds every passed context's numbers, one row per question and cell, and
`outputs/attempts.csv` every attempt's state. Both are rebuilt in full from the private store, so
they never depend on the order of collection. Of what Subfleet supplies, they take only a job id in
Subfleet's form (`JOB_ID`) and a finish time (`TIMESTAMP`).

A record from Subfleet of the wrong shape fails its attempt with a fixed problem, so one record never
stops a tick: a show record that reads as JSON but not as an object, or a job or lane row of the wrong
JSON type (`MALFORMED`), a launch or finalization record that does not read as a JSON object
(`RECORD_PROBLEM`), a stream that is not UTF-8 (`NOT_UTF8`), or a record whose inner shape the audit
cannot read (`AUDIT_PROBLEM`). No path is built from a lane's id unless it names a lane of its own job
(`lane_folder`). An attempt with no record to judge stays submitted, and each tick prints one fixed line
for it, `holding <job id>: ...`, that quotes nothing from Subfleet (`show`): when `runs show` prints
something that does not read as JSON, cannot start, cannot take the id or times out (`HOLD_UNREAD`), and
when Subfleet neither shows the job nor keeps rows for it in its archive (`HOLD_UNKNOWN`).

A job that Subfleet's retention archived counts as restored only when every file collect reads from it
is back and whole, and every lane folder its rows name is back (`restored`); the restore's exit code proves
nothing. A lane row gives only the lane's state, so the rows cannot tell a lane that launched and gave no
answer from one that never launched; only the lane's folder can show a launch record. Once this package's
marker (`_mark`) says its restore stopped or verified the files and anything stands at the job's path
under Subfleet's jobs, collect never restores the job again: a verified job counts only while its files
are the ones the marker lists, each with the SHA-256 it records, and otherwise the attempt holds until a
person clears the folder (`HOLD_CHANGED`, `HOLD_STOPPED`). A marker that cannot be read or written holds
the job too (`HOLD_MARKER`), so a marker never stops a tick.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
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


# A Subfleet job id: the date and time Subfleet made it, then a slug of at most 80 characters. ASCII digits only.
JOB_ID = re.compile(r"\d{8}-\d{6}-[A-Za-z0-9._-]{1,80}", re.ASCII)
# Who read a text, for the public record: the reader's model, and its Subfleet job when a lane read it. Nothing else.
READER = re.compile(rf"{re.escape(audit.CLAUDE_MODEL)}(?:, Subfleet job {JOB_ID.pattern})?", re.ASCII)
# A time as Subfleet writes one, with its zone. `timestamp` keeps a `finished_at` only in this form.
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})", re.ASCII)
# A job id that is one plain folder name. Each lane attempt's id is its job's id, `/a` and the attempt's number.
_FOLDER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_LANE_NUMBER = re.compile(r"a[1-9][0-9]{0,3}", re.ASCII)
# The fixed problems a record of the wrong shape gives its attempt.
MALFORMED = "subfleet: the job's record is malformed"
RECORD_PROBLEM = "records: {} does not read as a JSON object"
NOT_UTF8 = "records: the event stream is not valid UTF-8"
AUDIT_PROBLEM = "records: the audit could not read the attempt's records"
# The launch shape of a lane whose launch record is there but yields no shape: one no dry run tried (`lane_launches`).
UNREADABLE = "unreadable"
# What `show` gives for a record that reads as JSON `null`: not None, which means no record, and not an object.
NULL_RECORD = ("null",)
# The fixed lines a tick prints for each job it holds, one a tick. Each names the job by its id in Subfleet's form,
# or by `UNNAMED` (`_named`), and quotes nothing Subfleet printed.
UNNAMED = "a job whose id is not in Subfleet's form"
HOLD_UNREAD = "holding {}: Subfleet's record of the job could not be read; its attempt waits for the next tick"
HOLD_UNKNOWN = ("holding {}: Subfleet does not show the job, and its archive holds no rows for it that collect can read; "
                "its attempt waits until Subfleet shows the job")  # fmt: skip
HOLD_STOPPED = ("holding {}: its files are not back whole from Subfleet's archive (a restore stopped, or left a file or "
                "lane folder missing or cut short); its attempt waits until a restore finishes (clear the job's folder "
                "under Subfleet's jobs)")  # fmt: skip
HOLD_CHANGED = ("holding {}: its files differ from those a restore verified; its attempt waits until a restore "
                "finishes (clear the job's folder under Subfleet's jobs)")  # fmt: skip
HOLD_MARKER = ("holding {}: the private store's restore marker for the job cannot be read or written; its attempt "
               "waits until a person repairs the private store's restored/ folder")  # fmt: skip
# What `cutoff flags` sets before each line of a text, so no text can pass for a heading or a key line.
TEXT_PREFIX = "    > "
# Every control character but the tab, and the two Unicode separators: each could start a line or move the cursor.
_CONTROL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029]")


def timestamp(value) -> str | None:
    """`value` when it is a time in Subfleet's form (`TIMESTAMP`) of at most 40 characters; otherwise None."""
    return value if isinstance(value, str) and len(value) <= 40 and TIMESTAMP.fullmatch(value) else None


def public_job_id(job_id) -> str:
    """A job id as the public tables give it: in Subfleet's form (`JOB_ID`), or empty."""
    return job_id if isinstance(job_id, str) and JOB_ID.fullmatch(job_id) else ""


def lane_folder(job_id, attempt_id) -> Path | None:
    """Where Subfleet keeps one lane attempt's files. None unless the job id is one plain folder name and
    `attempt_id` is `<job_id>/a<n>`, so no path is ever built from a row that names anything else."""
    if not (isinstance(job_id, str) and isinstance(attempt_id, str) and _FOLDER_NAME.fullmatch(job_id)):
        return None
    job, slash, lane = attempt_id.rpartition("/")
    if not (slash and job == job_id and _LANE_NUMBER.fullmatch(lane)):
        return None
    return paths.JOBS / job_id / lane


def _object(data: bytes) -> dict | None:
    """The JSON object `data` holds, or None when it holds no whole one: cut short, not UTF-8, nested deeper than
    the parser goes, or another JSON type."""
    try:
        obj = json.loads(data.decode())
    except (ValueError, RecursionError):
        return None
    return obj if isinstance(obj, dict) else None


def _whole_stream(data: bytes) -> bool:
    """Whether an event stream ends with a whole JSON event, as one cut short within an event does not."""
    lines = [ln for ln in data.split(b"\n") if ln.strip()]
    return bool(lines) and _object(lines[-1]) is not None


def _stream(lane: Path) -> Path:
    """A lane's event stream: its `stream.jsonl`, or its `stdout` when Subfleet kept no such file."""
    return lane / "stream.jsonl" if (lane / "stream.jsonl").exists() else lane / "stdout"


def _shape(launch: dict) -> str | None:
    """The launch's shape (`audit.launch_shape`), or None for one the audit cannot hash."""
    try:
        return audit.launch_shape(launch)
    except (TypeError, ValueError, RecursionError):
        return None


def _named(job_id) -> str:
    """How a holding line names a job: by its id in Subfleet's form (`JOB_ID`), or by fixed words, so a line never
    prints a control character, a lone surrogate or other text from an id Subfleet gave."""
    return job_id if isinstance(job_id, str) and JOB_ID.fullmatch(job_id) else UNNAMED


def show(job_id: str):
    """A job's record as `subfleet runs show` gives it, or, once Subfleet's retention has archived the
    finished job, as `archived` reads it back. Output that reads as JSON of another type comes back as it
    reads (JSON `null` as `NULL_RECORD`), so the caller fails the attempt (`MALFORMED`, `dryrun.JOB_RECORD`).
    None means no record to judge, and comes with one fixed line, `holding <job id>: ...`, that quotes nothing
    from Subfleet: output that does not read as JSON, a command that cannot start or times out, or an id that
    the command cannot take (`HOLD_UNREAD`), or a job Subfleet has no record of (`archived`)."""
    if not isinstance(job_id, str):
        print(HOLD_UNREAD.format(UNNAMED))
        return None
    try:
        proc = subprocess.run(["subfleet", "runs", "show", job_id, "--json"], capture_output=True, text=True, timeout=60)
    except (subprocess.TimeoutExpired, OSError, ValueError):  # ValueError covers a NUL and UnicodeError a surrogate
        print(HOLD_UNREAD.format(_named(job_id)))
        return None
    if proc.returncode != 0:
        return archived(job_id)
    try:
        info = json.loads(proc.stdout)
    except (ValueError, RecursionError):
        print(HOLD_UNREAD.format(_named(job_id)))
        return None
    return NULL_RECORD if info is None else info


def archived(job_id: str) -> dict | None:
    """A finished job that Subfleet's retention moved to its archive, which `subfleet runs show` no
    longer knows: put its files back with `subfleet retention restore`, then read the job and attempt
    rows the archive keeps, in the shape `runs show` gives. None, with one fixed holding line, when there is
    no such archive or no rows in it that read (`HOLD_UNKNOWN`), or the files are not back whole (`restored`),
    so the attempt stays submitted and the next collection tries again. A row of another JSON type stays
    among the rows, so `collect_attempt` fails its attempt as it does for one `runs show` gives.

    A marker in PRIVATE/restored/ records where this package's own restore of the job stands (`_mark`). Once
    it says `verified` or `stopped` and anything stands at the job's path under Subfleet's jobs, no restore
    runs again: Subfleet never restores over a folder, so a person clears it first (`HOLD_CHANGED`,
    `HOLD_STOPPED`). A marker that cannot be read or written holds the job (`HOLD_MARKER`)."""
    if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
        print(HOLD_UNKNOWN.format(_named(job_id)))
        return None
    rows_path = paths.JOBS.parent / "archive" / job_id / "rows.json"
    try:
        rows = json.loads(rows_path.read_text())["rows"]
        jobs = [r for r in rows["jobs"] if not isinstance(r, dict) or r.get("job_id") == job_id]
        attempts = [a for a in rows["attempts"] if not isinstance(a, dict) or a.get("job_id") == job_id]
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        print(HOLD_UNKNOWN.format(job_id))
        return None
    if restored(job_id, attempts):
        return {"job": jobs[0] if jobs else {}, "attempts": attempts}
    folder = paths.JOBS / job_id
    mark = _marked(job_id)
    if mark is None:
        print(HOLD_MARKER.format(job_id))
        return None
    if mark.get("state") in ("verified", "stopped") and os.path.lexists(folder):
        print((HOLD_CHANGED if mark["state"] == "verified" else HOLD_STOPPED).format(job_id))
        return None
    if not _mark(job_id, state="restoring"):  # nothing an earlier restore verified or left stands for this one
        print(HOLD_MARKER.format(job_id))
        return None
    try:
        proc = subprocess.run(["subfleet", "retention", "restore", job_id], capture_output=True, text=True, timeout=120)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        proc = None
    # The exit code alone proves nothing: every file collect reads must be back and whole.
    files = _whole(job_id, attempts) if proc is not None and proc.returncode == 0 and folder.is_dir() else None
    if files is None:
        # Subfleet's restore copies file by file and never writes over a folder, so the folder a restore
        # leaves when it stops, or when it exits 0 with a file or lane folder missing or cut short, waits for a person.
        print((HOLD_STOPPED if _mark(job_id, state="stopped", folder=_identity(folder)) else HOLD_MARKER).format(job_id))
        return None
    if not _mark(job_id, state="verified", files=files):
        print(HOLD_MARKER.format(job_id))
        return None
    return {"job": jobs[0] if jobs else {}, "attempts": attempts}


def _mark(job_id: str, **record) -> bool:
    """Record where this package's own restore of an archived job stands, in PRIVATE/restored/<job id>:
    `restoring` from the moment it starts, then `stopped` with the folder it left (`_identity`) or
    `verified` with the SHA-256 of each file it found whole (`_whole`). False when the marker cannot be
    written (a folder in its place, no permission), and `archived` then holds the job."""
    try:
        store.write_atomic(paths.PRIVATE / "restored" / job_id, json.dumps({**record, "at": store.now()}) + "\n")
    except OSError:
        return False
    return True


def _marked(job_id: str) -> dict | None:
    """What `_mark` last recorded for the job; empty when it recorded nothing or nothing that reads, as with a
    marker an earlier version wrote (a bare time), which names no file. None when the marker is there but
    cannot be read (a folder in its place, no permission), which holds the job."""
    try:
        mark = json.loads((paths.PRIVATE / "restored" / job_id).read_text())
    except FileNotFoundError:
        return {}
    except OSError:
        return None
    except (ValueError, RecursionError):
        return {}
    return mark if isinstance(mark, dict) else {}


def _identity(folder: Path) -> list[int] | None:
    """Which folder this is, so a marker about one never speaks for another put in its place."""
    try:
        st = folder.stat()
    except OSError:
        return None
    return [st.st_dev, st.st_ino]


def _whole(job_id: str, attempts: list) -> dict[str, str] | None:
    """The SHA-256 of each file collect reads from an archived job, by its path in the job's folder, when every one
    is there and whole; None when any is missing or cut short. Every lane folder the rows name must be back: a
    lane row gives only the lane's state, and a lane that did not answer may have failed before it launched or
    after, so the rows cannot tell a lane that launched from one that never did, and only its folder can show
    its launch record. For each lane that answered: its launch and finalization records (each a JSON object),
    its prompt as sent (not empty) and its event stream (`_whole_stream`). For each other lane that launched, as
    its launch record shows: that record. A row that names no lane of this job (`lane_folder`) builds no path;
    `collect_attempt` deals with it."""
    files: dict[str, str] = {}
    for lane in attempts:
        folder = lane_folder(job_id, lane.get("attempt_id")) if isinstance(lane, dict) else None
        if folder is None:
            continue
        if not folder.is_dir():
            return None  # a lane the rows name whose folder is not back
        if lane.get("state") == "succeeded":
            read = [folder / "launch.json", folder / "finalization.json", folder / "prompt.sent.md", _stream(folder)]
        elif os.path.lexists(folder / "launch.json"):
            read = [folder / "launch.json"]
        else:
            continue  # the lane failed before Subfleet launched the provider
        for path in read:
            try:
                data = path.read_bytes()
            except OSError:
                return None
            if path.suffix == ".json":
                whole = _object(data) is not None
            else:
                whole = bool(data) if path.name == "prompt.sent.md" else _whole_stream(data)
            if not whole:
                return None
            files[f"{folder.name}/{path.name}"] = hashlib.sha256(data).hexdigest()
    return files


def restored(job_id: str, attempts: list) -> bool:
    """Whether an archived job's files are back under Subfleet's jobs and whole (`_whole`), as after a restore by
    this package or a complete one by hand. The folder alone proves nothing, and neither does a restore's exit
    code. What this package recorded about its own restore (`_mark`) can only hold the job back:

    - `restoring`: a restore began and no end is on record (the tick died meanwhile), so nothing there counts;
    - `stopped`: nothing in the folder that restore left counts, since a prompt cut short, or a lane's folder
      never copied, reads like a whole job; another folder in its place is judged by its files;
    - `verified`: the files collect reads must be the ones that restore found whole, each with the SHA-256 it
      had then, no file missing and none added.

    A marker that cannot be read holds the job too. A person clears the folder Subfleet's jobs hold for a job
    held this way, and the next restore starts clean."""
    if not (isinstance(job_id, str) and _FOLDER_NAME.fullmatch(job_id)):
        return False
    folder = paths.JOBS / job_id
    if not folder.is_dir():
        return False
    mark = _marked(job_id)
    if mark is None:
        return False
    state = mark.get("state")
    if state == "restoring" or (state == "stopped" and mark.get("folder") == _identity(folder)):
        return False
    files = _whole(job_id, attempts)
    if files is None:
        return False
    if state == "verified":
        return files == mark.get("files")
    return True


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


def _record(path: Path, problems: list[str]) -> dict | None:
    """A kept JSON record: the object it holds, or None when there is no such file. One that does not read as a
    JSON object reads as None and adds a fixed problem."""
    if not os.path.lexists(path):
        return None
    try:
        obj = _object(path.read_bytes())
    except OSError:
        obj = None
    if obj is None:
        problems.append(RECORD_PROBLEM.format(path.name))
    return obj


def judge(row: dict, folder: Path, prompt_sha256: str | None = None) -> dict:
    """Audit one collected attempt's files and check its answer. Returns the attempt's record:
    state `passed`, `failed` or `review`, with the problems found. A record that does not read fails the
    attempt with a fixed problem, and the audit then reads it as missing. The audit gets a JSON object for
    the launch and an object or nothing for the finalization; if it still cannot read a record's inner
    shape, the attempt fails with `AUDIT_PROBLEM`."""
    records: list[str] = []
    stream_path = folder / "stream.jsonl"
    raw = stream_path.read_bytes() if stream_path.is_file() else b""
    try:
        stream = raw.decode()
    except UnicodeDecodeError:
        stream = raw.decode(errors="replace")
        records.append(NOT_UTF8)
    launch = _record(folder / "launch.json", records) or {}
    finalization = _record(folder / "finalization.json", records)
    try:
        check = (audit.claude if row["family"] == "opus" else audit.codex)(stream, launch, finalization, paths.SANDBOX)
    except (AttributeError, TypeError, ValueError, LookupError, RecursionError):
        check = {"problems": [AUDIT_PROBLEM], "tool_calls": None, "model_served": None, "attested": False, "final": ""}
    problems = records + list(check["problems"])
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
    (folder / "final.md").write_text(final, errors="backslashreplace")  # a JSON stream can escape a lone surrogate
    # The whole kept stream, not just the answer: a context that read a folder note can name the word
    # in its reasoning or an earlier message and leave it out of its answer. No prompt holds the word.
    canary = audit.has_canary(stream, build.CANARY_WORD) or audit.has_canary(final, build.CANARY_WORD)
    if canary:
        problems.append("the context wrote the sandbox's code word: it read a folder note")
    record = {
        "launch_shape": _shape(launch),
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


def lane_launches(info: dict, folder: Path, job_id: str) -> list[str]:
    """One launch shape for each lane attempt in the job that left a launch record, answered or not, with
    each record that reads copied to `folder` as `launch.lane<k>.json`. A lane with no launch.json at all
    failed before Subfleet launched the provider and adds nothing. A lane whose launch.json is there but
    yields no shape (it cannot be read, does not hold a JSON object, or holds no arguments), or whose row
    names no lane of this job (`lane_folder`), adds `UNREADABLE` in place of a shape (`audit.launch_shape`,
    64 hex digits): no dry run tried it, so the dry run that cleared the attempt stops counting
    (`dryrun.launched_otherwise`)."""
    lanes = info.get("attempts") if isinstance(info, dict) else None
    if lanes is None:
        return []
    if not isinstance(lanes, list):
        return [UNREADABLE]
    shapes = []
    for k, lane in enumerate(lanes, 1):
        lane_dir = lane_folder(job_id, lane.get("attempt_id")) if isinstance(lane, dict) else None
        if lane_dir is None:
            shapes.append(UNREADABLE)
            continue
        record = lane_dir / "launch.json"
        if not os.path.lexists(record):
            continue
        try:
            data = record.read_bytes()
        except OSError:
            shapes.append(UNREADABLE)
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"launch.lane{k}.json").write_bytes(data)
        launch = _object(data)
        shapes.append((_shape(launch) if launch is not None else None) or UNREADABLE)
    return shapes


def _malformed(att: dict) -> bool:
    """Fail an attempt whose Subfleet record has the wrong shape; the tick goes on to the next attempt."""
    att.update(state="failed", problems=[MALFORMED])
    return True


def collect_attempt(row: dict, meta: dict, att: dict) -> bool:
    """Bring one submitted attempt up to date. Returns whether its state changed. A record from Subfleet
    of the wrong JSON type (the job id, the show record, its job row, the list of lane rows or a row in
    it), or an answering lane whose row names no lane of this job, fails the attempt (`MALFORMED`)
    instead of stopping the tick. An attempt with no record to judge stays submitted, and `show` prints
    why, one fixed line a tick."""
    job_id = att.get("job_id")
    if not isinstance(job_id, str):
        return _malformed(att)  # an id that is not text names no job to ask Subfleet about
    info = show(job_id)
    if info is None:
        return False  # `show` printed the holding line
    job = info.get("job") if isinstance(info, dict) else None
    job = {} if job is None and isinstance(info, dict) else job
    if not isinstance(job, dict) or not isinstance(job.get("state"), (str, type(None))):
        return _malformed(att)
    if job.get("state") not in FINISHED:
        return False
    att["job_state"], att["finished_at"] = job["state"], timestamp(job.get("finished_at"))
    folder = store.contexts_dir() / meta["context"] / f"a{att['attempt']}"
    # Every lane that started, answered or not, shows its launch to the dry run that cleared the attempt.
    att["lane_launch_shapes"] = lane_launches(info, folder, job_id)
    lanes = [] if info.get("attempts") is None else info["attempts"]
    if not isinstance(lanes, list) or not all(isinstance(a, dict) for a in lanes):
        return _malformed(att)
    done = [a for a in lanes if a.get("state") == "succeeded"]
    if not done:
        # A job that ended before any lane started it (cancelled or expired in the queue) never ran.
        att["state"] = "lost" if lanes else "withdrawn"
        return True
    src = lane_folder(job_id, done[-1].get("attempt_id"))
    if src is None:
        return _malformed(att)  # no path is built from an id that names anything but a lane of this job
    folder.mkdir(parents=True, exist_ok=True)
    for source, name in [*((src / n, n) for n in KEPT), (_stream(src), "stream.jsonl")]:
        try:
            if source.is_file():
                shutil.copyfile(source, folder / name)
        except OSError:
            continue  # a record that cannot be copied is missing to the audit, which then fails the attempt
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
                canary=int(bool(att.get("canary"))), job_id=public_job_id(att.get("job_id")),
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
                    "context": r["context"], "attempt": att["attempt"], "job_id": public_job_id(att.get("job_id")),
                    "state": att["state"], "problems": " | ".join(att.get("problems") or []),
                    "tool_calls": att.get("tool_calls", ""), "model_served": att.get("model_served") or "",
                    "attested": att.get("attested", ""), "lead_sha256": att.get("lead_sha256") or "",
                    "repairs": att.get("repairs", ""), "prior_key": att.get("prior_key") or "",
                    "canary": att.get("canary", ""), "dispatched_at": att.get("dispatched_at", ""),
                    "finished_at": timestamp(att.get("finished_at")) or "",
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


def _escape(char: str) -> str:
    return f"\\x{ord(char):02x}" if ord(char) < 0x100 else f"\\u{ord(char):04x}"


def _text_lines(text: str) -> list[str]:
    """A text as the reading sheet shows it: each of its lines after `TEXT_PREFIX`. A line ends only at a line
    feed, which drops one carriage return right before it; a final line feed starts no empty line. Every other
    control character but the tab, a lone carriage return, VT, FF, FS to US and NEL among them, shows as `\\xNN`,
    and U+2028 and U+2029 as `\\uNNNN`, so nothing in a text starts a line of its own or moves the cursor."""
    parts = text.split("\n")
    parts = [p[:-1] if p.endswith("\r") else p for p in parts[:-1]] + parts[-1:]
    if len(parts) > 1 and parts[-1] == "":
        parts.pop()
    return [TEXT_PREFIX + _CONTROL.sub(lambda m: _escape(m[0]), part) for part in parts]


def reading_sheet() -> str:
    """What `cutoff flags` prints: the reader's rule, the public reason codes, then each text with its
    key, count and decision under its rubric's heading. Nothing names a text's arm, share, model or answer.
    Each line of a text starts with `TEXT_PREFIX` (`_text_lines`), so no text can pass for a heading or a
    key line."""
    lines = [READING_RULE, "", "File each text with --clean or --contaminated and its key, --code naming one public "
             "reason below, --reason in your own words (it stays private) and --reader."]  # fmt: skip
    for decision, codes in REASON_CODES.items():
        lines += [f"  {decision}:"] + [f"    {code}: {why}" for code, why in codes.items()]
    texts = flagged()
    for rubric, heading in RUBRIC_HEADINGS.items():
        lines += ["", heading]
        for key, rec in sorted(texts.items()):
            if rec["rubric"] == rubric:
                lines += ["", f"{short_key(key)}  x{rec['count']}  {rec['decision'] or 'unread'}", *_text_lines(rec["text"])]
    return "\n".join(lines) + "\n"


def decide(key_prefix: str, decision: str, reason: str, reader: str = "", *, code: str = "") -> int:
    """File a reading decision for the one flagged text whose key starts with `key_prefix`. The public
    record takes `code`, one of the decision's fixed reasons (`REASON_CODES`), and `reader`, the model
    that read the text and its Subfleet job when a lane read it. `reason`, the reader's own words, goes
    to the private record beside the text, since it can quote it. The filing holds the store's lock from
    its check to its last write, so no second filing or tick comes between them."""
    with store.lock():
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
            print(f"name the reader with --reader: {audit.CLAUDE_MODEL}, and `, Subfleet job <job id>` when a lane "
                  "read it")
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

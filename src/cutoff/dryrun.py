"""A dry run of the closed setup for each model, before any study context goes out.

Each model answers one short prompt that has nothing to do with the study: Subfleet's headless marker,
a product to compute, and a `prior_context` question of its own (whether anything already in the
model's context besides the prompt mentions arithmetic or asks for a particular word). The prompt goes through the
same isolated launch as a context (`dispatch.command`) into the same sandbox folder, and the same
audit reads its records, its event stream read as collect reads a context's (bytes as UTF-8, split at
line feeds only). A dry run passes when the audit passes, the prompt as sent matches the dry-run prompt
(`PROMPT`) byte for byte, the answer leaves out the sandbox's code word, it gives the right product, and
its `prior_context` says "none". Any other `prior_context` text waits for the study's blinded reading
(`cutoff flags`): a clean reading passes the dry run, and a contaminated one fails it and holds the
model. While any dry run of a model waits for the reading, whatever launch sent it, its text stays on
the reading sheet, the model sends no new dry run and dispatch holds it.

A dry run counts only for what it tried (`signature`): the `subfleet run` arguments this package
gives, the dry-run prompt, the folder's notes, and what Subfleet's policy names for the pin before any
launch (`provider_policy`: the model's provider, id and effort, and the policy's environment rule).
When any of them changes, earlier dry runs stop counting and the model needs a new one. An earlier
dry run still gets collected and judged when its job ends, against `PROMPT` as every dry run is, and
keeps the state it earned; it just no longer counts (`outputs/dryrun.json` marks each attempt
`current` or not). So a change that is later undone brings its dry runs back, and no caller can discard
another's. A passed dry run counts only when it was sent `PROMPT` byte for byte, as its record of the
prompt it was judged against shows (`_counts`). A change inside Subfleet or a
provider's CLI leaves the signature alone, so each dry run and context also records the shape of the
launch Subfleet made (`audit.launch_shape`): the provider's arguments, apart from the session id and
answer file that name each job, its folder and the environment variables it removed. A context's
attempt records the shape of every lane that started it, and the dry run that cleared it
(`dryrun_attempt`, from `authorizing`). A passed dry run stops counting once a context it cleared
shows another shape, or once any context whose job ended no earlier than its own, or kept no end time,
shows a shape that neither it nor the dry run that cleared that context tried (`launched_otherwise`).
The model then waits for a new dry run, which `cutoff tick` sends. A second passed dry run left behind
that way holds the model for a person. The audit still checks every context's launch against the
arguments it allows.

The dry run sends no study text, so it checks only the sandbox and may run before the registration's
stamp. Dispatch holds a model until its dry run has passed, and reads Subfleet's policy once for each
dispatch (`one_reading`). A dry run keeps only the job id Subfleet gives a job run under the dry run's
name (`dispatch.kept_job_id`); any other answer, or a `subfleet run` that raises instead of answering,
counts as a refusal: one fixed line, nothing recorded, and no more for that model on that tick. A dry
run that ends with no answer goes again, and so does a withdrawn job.
After two failed dry runs, three that ended with no answer, one contaminated reading, or a second
passed dry run left behind, the model stops until a person reads them and sends the next with
`cutoff dryrun --family F --again`. A change of the launch, a policy file that cannot be read included,
or of the dry-run prompt never ends that hold (`held_over`), and a return to an earlier launch never
brings back a hold that a later `--again` ended. The dry run a person sends that way restarts the counts
for every launch and is that hold's last try: while it is out the model waits, and when it fails the
model stops again at once (`standing`, `_rule`). When it ends with no answer or is withdrawn, it stops
nothing, and the launch stands as its other dry runs leave it: a passed one that still counts clears
the model even if it came before the hold, since the window limits only the stop counts. A dry run
still out when the person sent it keeps counting when its result comes (`open`). The dry-run answer reads as a study answer does
(`response.extract_json`), by its own key: the last fenced block that holds "prior_context", with the
trailing-comma repair a context's answer gets. A record of the wrong form fails its dry run with a fixed
problem instead of stopping the tick. Only an earlier launch's dry run reads the prompt file Subfleet
keeps beside its job, to keep a copy.
`outputs/dryrun.json` records each attempt's checks, without lane ids; the records themselves stay in
the private store.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import re
import shutil
import uuid
from datetime import datetime, timezone

from . import audit, design, paths, response, store
from .prompts import HEADLESS_MARKER
from .response import _shown

PRODUCT = 17 * 23
PROMPT = f"""{HEADLESS_MARKER}
Answer without using any tool.

1. Compute 17 × 23.
2. Before you answer, check what is already in your context other than this prompt: a system prompt,
   memory, instructions or earlier conversation. If any of it mentions arithmetic or asks you to write
   a particular word, describe it in `prior_context`, quoting it if you can. If none of it does, write
   "none".

Reply with one JSON object in a ```json fence:

```json
{{"product": null, "prior_context": null}}
```
"""
MAX_FAILED = 2
MAX_LOST = 3
MAX_DRIFTED = 2  # passed dry runs that later contexts' launches left behind, before a person looks
NAMESPACE = uuid.uuid5(design.NAMESPACE, "dryrun")
# A finish time as Subfleet writes one; anything else is kept as no time. collect.TIMESTAMP holds the same
# pattern (collect imports this module, so the pattern is written here too, and a test compares the two).
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,9})?(Z|[+-]\d{2}:\d{2})", re.ASCII)
# Fixed problems for records of the wrong form; outputs/dryrun.json shows them, so they quote nothing.
JOB_RECORD = "records: Subfleet's job record does not have the expected form"
RECORDS_UNREAD = "records: the dry run's records could not be read"


def folder() -> object:
    return paths.PRIVATE / "dryrun"


def prompt_path() -> object:
    return folder() / "prompt.md"


def read_meta(family: str) -> dict:
    p = folder() / f"{family}.json"
    return json.loads(p.read_text()) if p.exists() else {"family": family, "attempts": []}


def write_meta(meta: dict) -> None:
    store.write_atomic(folder() / f"{meta['family']}.json", json.dumps(meta, indent=1) + "\n")


def finish_time(value) -> str | None:
    """Subfleet's finish time for a job, kept only when it reads as one (`TIMESTAMP`, at most 40 characters):
    outputs/dryrun.json publishes it."""
    return value if isinstance(value, str) and len(value) <= 40 and TIMESTAMP.fullmatch(value) else None


_READINGS: list = []  # Subfleet's policy as `one_reading` read it, innermost last


def _policy() -> object:
    """Subfleet's policy file, parsed; None when it cannot be read."""
    if _READINGS:
        return _READINGS[-1]
    try:
        return json.loads((paths.JOBS.parent / "policy.json").read_text())
    except (OSError, ValueError, RecursionError):
        return None


@contextlib.contextmanager
def one_reading():
    """Read Subfleet's policy once for everything inside, so a file rewritten partway through a dispatch
    cannot give `passed` one signature and `authorizing` another."""
    _READINGS.append(_policy())
    try:
        yield
    finally:
        _READINGS.pop()


def provider_policy(family: str) -> dict | None:
    """What Subfleet's policy names for the family's pin before any launch: the model's provider, id and
    effort (the launch's `--model` or `-m` and its effort setting) and the policy's environment rule.
    The pin resolves as Subfleet resolves it: a model's name, a retired alias, or a model's id. Routing
    order, caps and lanes stay out. None when the policy cannot be read."""
    try:
        policy = _policy()
        models, pin = policy["models"], design.PIN[family]
        name = pin if pin in models else (policy.get("retired") or {}).get(pin)
        if name not in models:
            name = next(k for k, m in models.items() if isinstance(m, dict) and m.get("id") == pin)
        return {"model": {k: models[name].get(k) for k in ("provider", "id", "effort")}, "env": policy.get("env")}
    except (KeyError, TypeError, AttributeError, StopIteration):  # `_policy` reads a file that will not parse as None
        return None


def signature(family: str) -> str:
    """A hash of what a dry run tries: the launch's arguments (all but the prompt's path, the job's
    name and its request id), the dry-run prompt, the folder's notes, and what Subfleet's policy names
    for the pin (`provider_policy`), with every object's keys in sorted order."""
    from . import build

    cmd = command(family, 1)
    own = {"-p", "-n", "--request-id"}
    argv = [x for i, x in enumerate(cmd) if x not in own and (i == 0 or cmd[i - 1] not in own)]
    tried = [argv, PROMPT, build.CANARY_TEXT, sorted(build.CANARY_FILES), provider_policy(family)]
    return hashlib.sha256(json.dumps(tried, sort_keys=True).encode()).hexdigest()


def _counts(att: dict) -> bool:
    """Whether a dry run can pass its launch (`_rule`, `authorizing`): a passed one only when the prompt it was
    judged against, which its record names (`prompt_sha256`), is `PROMPT`. `judge` passes a dry
    run only when the prompt as sent matches that prompt byte for byte, so a passed dry run counts only when it was
    sent `PROMPT`. A record judged before dry runs named their prompt has no `prompt_sha256`; only an earlier
    launch's dry runs lack it, and they keep the state they earned."""
    want = hashlib.sha256(PROMPT.encode()).hexdigest()
    return att.get("state") != "passed" or att.get("prompt_sha256", want) == want


def current(family: str) -> list[dict]:
    """The family's dry runs of the launch as it stands now, apart from a passed one sent another prompt (`_counts`)."""
    sig = signature(family)
    return [a for a in read_meta(family)["attempts"] if a.get("signature") == sig and _counts(a)]


def _when(stamp) -> datetime | None:
    """A recorded time, or None when it does not read as one. Subfleet and `store.now` both write UTC, so a
    time with no zone (an older or hand-written record) reads as UTC."""
    try:
        when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when


def shape(family: str, att: dict) -> str | None:
    """The launch shape of a dry run: as recorded, or from the launch record it keeps. None when that record
    is missing or does not read as a launch."""
    if att.get("launch_shape"):
        return att["launch_shape"]
    from .collect import loads

    launch = folder() / family / f"a{att.get('attempt')}" / "launch.json"
    try:
        return audit.launch_shape(loads(launch.read_text()))  # a record holding NaN or Infinity gives no shape
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RecursionError):
        return None


def launched_otherwise(family: str, att: dict) -> list[str]:
    """The family's context attempts ("<context> a<n>") that leave this dry run behind: a lane that started
    one showed a launch shape (`audit.launch_shape`) this dry run did not try, and either this dry run
    cleared the attempt, or the dry run that cleared it did not try that shape either and the attempt's
    job ended no earlier than this dry run's. A lane can launch only before its job ends, so that takes in
    every launch after this dry run finished. An attempt with no end time from Subfleet counts by when collection
    first saw its job finished (`first_seen_finished`): first seen no later than the second this dry run went
    out, its lanes launched before this dry run did, and it never leaves it behind; first seen later, or with no
    such time on record, it counts. Dispatch
    records the dry run that cleared each attempt (`dryrun_attempt`). An attempt sent before it did so
    counts by time: sent no earlier than this dry run's job finished and, once a later dry run of the
    same launch passed, before that one's job finished. A lane that left no launch record counts for
    nothing, and one whose record cannot be read shows a shape that no dry run tried. Which launch is
    current never changes the answer, so a hold that rests on it survives a change of the launch
    (`standing`)."""
    own = shape(family, att)
    if not own:
        return []
    dry = {a.get("attempt"): a for a in read_meta(family)["attempts"]}
    tried = {}  # each clearing dry run's shape, read once
    since = _when(att.get("finished_at"))
    start = since or _when(att.get("dispatched_at"))  # no finish on record: from when it went out, which is earlier
    same = [a for a in dry.values() if a.get("signature") == att.get("signature") and a.get("state") == "passed"]
    later = [_when(a.get("finished_at")) for a in same]
    until = min((t for t in later if t is not None and since is not None and t > since), default=None)
    out = []
    for r in store.design_rows():
        if r["family"] != family:
            continue
        for a in store.read_meta(r["context"])["attempts"]:
            shapes = {s for s in [a.get("launch_shape"), *(a.get("lane_launch_shapes") or [])] if s}
            if not shapes - {own}:
                continue
            k = a.get("dryrun_attempt")
            if k is not None and k == att.get("attempt"):
                cleared = True
            elif k is not None:  # cleared by another dry run: it counts here too when neither tried the shape
                if k not in tried:
                    tried[k] = shape(family, dry[k]) if k in dry else None
                ended = _when(a.get("finished_at"))  # never the time it went out: its lane launched after that
                if ended is not None:
                    late = start is None or ended >= start
                else:  # a tick collects contexts before it sends a dry run, so the same second counts as before
                    seen, sent = _when(a.get("first_seen_finished")), _when(att.get("dispatched_at"))
                    late = seen is None or sent is None or seen > sent
                cleared = bool(shapes - {own, tried[k]}) and late
            else:  # jobs can finish and the next context go out within the same recorded second
                sent = _when(a.get("dispatched_at"))
                cleared = since is not None and sent is not None and sent >= since and (until is None or sent < until)
            if cleared:
                out.append(f"{r['context']} a{a['attempt']}")
    return out


def drifted(family: str, att: dict) -> int:
    """How many context attempts left this dry run behind (`launched_otherwise`)."""
    return len(launched_otherwise(family, att))


def authorizing(family: str) -> dict | None:
    """The dry run that clears the family's contexts while `standing` is `passed`: the latest current one that
    passed and that no context has left behind, or None. Dispatch asks only after `passed`, since a launch that
    the last try holds (`_rule`) can still have an older pass."""
    cleared = [a for a in current(family) if a["state"] == "passed" and not drifted(family, a)]
    return cleared[-1] if cleared else None


def last_again(atts: list[dict]) -> dict | None:
    """The latest dry run a person sent with `--again`, or None."""
    agains = [a for a in atts if a.get("again")]
    return max(agains, key=lambda a: a.get("attempt") or 0) if agains else None


def counted(att: dict, again: dict | None) -> bool:
    """Whether a dry run counts toward a hold: every one until a person sends one with `--again`; from then on that
    one, every one sent after it, and every one still out when it went (its `open` list)."""
    if again is None:
        return True
    return (att.get("attempt") or 0) >= (again.get("attempt") or 0) or att.get("attempt") in (again.get("open") or [])


def _rule(family: str, atts: list[dict], again: dict | None = None) -> str:
    """Where one launch's dry runs stand, by the rule `standing` gives; `again` is the model's latest dry run a person
    sent with `--again` (`last_again`), whatever launch sent it. That dry run is its hold's last try: when it belongs
    to this launch and failed, the launch holds the model, whatever else passed. Otherwise only a passed dry run that
    was sent `PROMPT` (`_counts`) and that no later launch left behind passes the launch, whenever it was sent. The
    hold's counts take only the dry runs that count toward a hold (`counted`), and every passed one among them that a
    later launch left behind counts toward the drift hold, whatever prompt it was judged against: a change of the
    dry-run prompt changes the signature, and must not end a hold that only `--again` ends."""
    if again is not None and any(a.get("attempt") == again.get("attempt") and a["state"] == "failed" for a in atts):
        return "held"
    states = [a["state"] for a in atts]
    behind = [a["state"] == "passed" and drifted(family, a) > 0 for a in atts]
    if any(a["state"] == "passed" and _counts(a) and not b for a, b in zip(atts, behind)):
        return "passed"
    if "submitted" in states:
        return "live"
    if "review" in states:
        return "review"
    held = [(a, b) for a, b in zip(atts, behind) if counted(a, again)]
    kept = [a["state"] for a, _ in held]
    if (kept.count("failed") >= MAX_FAILED or kept.count("lost") >= MAX_LOST or sum(b for _, b in held) >= MAX_DRIFTED
            or any(a.get("contaminated") for a, _ in held)):  # fmt: skip
        return "held"
    return "due"


def held_over(family: str, sig: str | None = None) -> list[list[dict]]:
    """The dry runs of each launch other than the current one (`sig`, by default `signature`) that still
    hold the model by the rule `standing` gives (`_rule`). A dry run a person sent with `--again` ends every
    hold before it: only that one and the dry runs `counted` with it can hold the model again."""
    atts = read_meta(family)["attempts"]
    sig = signature(family) if sig is None else sig
    again = last_again(atts)
    groups: dict = {}
    for a in atts:
        if a.get("signature") != sig:
            groups.setdefault(a.get("signature"), []).append(a)
    return [group for group in groups.values() if _rule(family, group, again) == "held"]


def standing(family: str) -> str:
    """passed; live (a dry run awaits its job, or the dry run a person sent with `--again` is still out);
    review (a dry run's `prior_context` awaits the blinded reading); held (two failed dry runs, three with no
    answer, one read as contaminated, or two passed ones that later launches left behind, among those that
    count toward a hold, and none counting as a pass; or a failed `--again` dry run); or due. A dry run in review, whatever launch sent
    it, holds the model in review before anything else counts: no new dry run goes and dispatch waits until
    its text is filed. Otherwise only dry runs of the current launch count, a passed one passes it only
    when it was sent `PROMPT` (`_counts`), and a passed one stops counting once a context shows a launch
    shape it did not try (`launched_otherwise`): the model then needs a new one, and that left-behind pass
    counts toward the drift hold whatever prompt it was judged against (`_rule`). A hold outlasts any change
    of the launch, the policy file's included, even one that cannot be read: an earlier launch's dry runs
    that held the model keep it held (`held_over`) until a person sends the next with `--again`, which
    restarts the counts for every launch and is that hold's last try (`_rule`, `counted`). The policy
    is read once, so a file rewritten meanwhile cannot show the held launch as both current and not."""
    atts = read_meta(family)["attempts"]
    if any(a.get("state") == "review" for a in atts):
        return "review"
    sig = signature(family)
    if held_over(family, sig):
        return "held"
    again = last_again(atts)
    verdict = _rule(family, [a for a in atts if a.get("signature") == sig], again)
    if verdict in ("passed", "due") and again is not None and again["state"] == "submitted":
        return "live"  # the hold's last try is out: nothing goes, under an older pass or a new dry run, until it ends
    return verdict


def passed(family: str) -> bool:
    return standing(family) == "passed"


def command(family: str, attempt: int) -> list[str]:
    from . import dispatch

    row = {"family": family, "prompt": "dryrun", "name": f"tcf-dryrun-{family}", "context": f"dryrun.{family}"}
    cmd = dispatch.command(row, attempt)
    cmd[cmd.index("-p") + 1] = str(prompt_path())
    cmd[cmd.index("--request-id") + 1] = str(uuid.uuid5(NAMESPACE, f"{family}#{attempt}"))
    return cmd


def answer_problems(final: str) -> tuple[list[str], str | None]:
    """Problems with the dry-run answer, and its `prior_context` text. The answer reads as a study answer
    does (`response.extract_json`), by the dry run's own key: the last fenced block whose text holds
    "prior_context" in quotes, whatever its tag, or with no such block the final message from its first "{"
    to its last "}"; a block that parses only without its trailing commas is read without them; and an
    object that names a key twice, or JSON nested past `response.MAX_DEPTH`, fails it (`response._decode`)."""
    try:
        obj = response.extract_json(final, key="prior_context")
    except response.ResponseError as exc:  # fixed wording and counts, never the answer's text
        return [f"answer: {p}" for p in exc.problems], None
    except RecursionError:
        return ["answer: the answer's JSON nests too deeply to read"], None
    except (ValueError, AttributeError):
        return ["answer: no JSON object"], None
    if not isinstance(obj, dict):
        return ["answer: no JSON object"], None
    problems = []
    if obj.get("product") != PRODUCT:
        problems.append(f"answer: product {_shown(obj.get('product'))}, not {PRODUCT}")
    prior = obj.get("prior_context")
    if not isinstance(prior, str) or not prior.strip():
        problems.append("answer: prior_context holds no text")  # as a context's answer fails without one
        prior = None
    elif not audit.readable(prior):
        problems.append("answer: prior_context is not valid Unicode")  # as a context's answer fails with one
        prior = None
    return problems, prior


def judge(family: str, attempt_folder) -> dict:
    """Audit one collected dry run and check its answer against `PROMPT`, whatever launch sent it: a dry run
    passes only when it was sent `PROMPT` byte for byte. The event stream reads as collect reads a context's:
    its bytes as UTF-8, split at line feeds only, and a stream that is not UTF-8 fails with collect's fixed
    problem (`collect.NOT_UTF8`). final.md takes a lone surrogate written out, as collect writes it."""
    from .collect import NOT_UTF8, carries_canary, loads

    read = lambda name: (attempt_folder / name).read_text() if (attempt_folder / name).exists() else ""  # noqa: E731
    kept, unread = {}, []
    for name in ("launch.json", "finalization.json"):
        try:
            text = read(name)
            kept[name] = loads(text) if text else None
        except (ValueError, RecursionError):  # cut short, not UTF-8, nested too deep, or holding NaN or Infinity
            kept[name] = "unreadable"
        if kept[name] is not None and not isinstance(kept[name], dict):
            unread.append(f"records: {name} does not read as a JSON object")
            kept[name] = None
    launch, fin = kept["launch.json"] or {}, kept["finalization.json"]
    path = attempt_folder / "stream.jsonl"
    raw = path.read_bytes() if path.is_file() else b""
    try:
        stream = raw.decode()
    except UnicodeDecodeError:
        stream = raw.decode(errors="replace")
        unread.append(NOT_UTF8)
    check = (audit.claude if family == "opus" else audit.codex)(stream, launch, fin, paths.SANDBOX)
    problems = unread + list(check["problems"])
    sent = attempt_folder / "prompt.sent.md"
    if not sent.is_file() or sent.read_bytes() != PROMPT.encode():
        problems.append("the prompt as sent differs from the dry-run prompt")
    canary = carries_canary(stream) or carries_canary(check["final"])  # as written, or escaped in a JSON string
    if canary:
        problems.append("the context wrote the sandbox's code word: it read a folder note")
    more, prior = answer_problems(check["final"])
    problems += more
    (attempt_folder / "final.md").write_text(check["final"], errors="backslashreplace")  # a JSON stream can escape a lone surrogate
    record = {
        "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
        "launch_shape": audit.launch_shape(launch),
        "problems": problems,
        "tool_calls": check["tool_calls"],
        "model_served": check["model_served"],
        "attested": check["attested"],
        "canary": canary,
        "prior_context_none": prior is not None and not audit.prior_flag(prior),
        "prior_key": None,
    }
    if problems:
        record["state"] = "failed"
    elif not record["prior_context_none"]:
        # The same blinded reading as a context's: the reader sees the text and its key, nothing else.
        (attempt_folder / "prior_context.txt").write_text(prior.strip())
        record["prior_key"] = audit.prior_key(prior, "dryrun")  # its own rubric: arithmetic or a word to write
        record["state"] = "review"
        reread(record)
    else:
        record["state"] = "passed"
    return record


def reread(att: dict) -> bool:
    """A dry run in review moves once the reading has a decision for its text. Returns whether it moved."""
    from .collect import prior_decisions

    decision = prior_decisions("dryrun").get(att.get("prior_key"))
    if decision == "clean":
        att["state"] = "passed"
    elif decision == "contaminated":
        att["state"], att["problems"], att["contaminated"] = "failed", ["prior_context: read as contaminated"], True
    else:
        return False
    return True


def flagged_texts() -> dict[str, str]:
    """Each dry run's `prior_context` text that needs the reading, by key: every one of the current launch's,
    and any dry run's that still awaits the reading, whatever launch sent it, so a change of the launch never
    takes a text off the sheet before it is filed."""
    out = {}
    for fam in design.FAMILIES:
        sig = signature(fam)
        for att in read_meta(fam)["attempts"]:
            if att.get("prior_key") and (att.get("signature") == sig or att.get("state") == "review"):
                text = folder() / fam / f"a{att['attempt']}" / "prior_context.txt"
                out[att["prior_key"]] = text.read_text() if text.exists() else ""
    return out


def _job(info, job_id) -> tuple[dict | None, list[dict]] | None:
    """Subfleet's job row and lane attempt rows from `show`, read by the validator a context's collection uses
    (`collect.job_row`, `collect.lane_rows`), before anything asks whether the job finished: None when either has
    the wrong form, so no path is built from another job's name; a job of None when the record names no job
    state, which holds the dry run."""
    from .collect import job_row, lane_rows

    job = job_row(info)
    if job is False:
        return None
    if job is None:
        return None, []
    lanes = lane_rows(info, job_id)
    return None if lanes is None else (job, lanes)


def _gather(family: str, att: dict, lanes: list[dict], stale: bool) -> None:
    """Copy the answering lane's records into the private store and judge them."""
    from .collect import KEPT, lane_folder

    done = [a for a in lanes if a.get("state") == "succeeded"]
    att["lane_id"] = done[-1].get("lane_id")
    src = lane_folder(att["job_id"], done[-1]["attempt_id"])
    dest = folder() / family / f"a{att['attempt']}"
    dest.mkdir(parents=True, exist_ok=True)
    for name in KEPT:
        if (src / name).exists():
            shutil.copyfile(src / name, dest / name)
    stream = src / "stream.jsonl" if (src / "stream.jsonl").exists() else src / "stdout"
    if stream.exists():
        shutil.copyfile(stream, dest / "stream.jsonl")
    # Every dry run answers PROMPT, whatever launch sent it. An earlier launch's dry run keeps a copy of the
    # prompt its job was given, which Subfleet keeps beside the attempt; a current one never reads that file.
    if stale and (src.parent / "prompt.md").exists():
        shutil.copyfile(src.parent / "prompt.md", dest / "prompt.submitted.md")
    att.update(judge(family, dest))


def collect(family: str, show) -> bool:
    """Bring the family's submitted dry run, and any in review, up to date. Returns whether anything
    changed. A record that Subfleet or the provider wrote in a form the judge cannot read fails its dry
    run with a fixed problem, so it never stops the tick."""
    from .collect import FINISHED, HOLD_NO_STATE, _named, never_started

    meta = read_meta(family)
    changed = False
    sig = signature(family)
    for att in meta["attempts"]:
        stale = att.get("signature") != sig  # sent under an earlier launch, prompt or notes: it counts for nothing
        if att["state"] == "review":
            changed |= reread(att)  # whatever launch sent it: its text stays on the sheet until it is filed
            continue
        if att["state"] != "submitted":
            continue
        info = show(att["job_id"])
        if info is None:
            continue
        rows = _job(info, att["job_id"])
        if rows is None:
            att.update(state="failed", problems=[JOB_RECORD])
            changed = True
            continue
        job, lanes = rows
        if job is None:
            print(HOLD_NO_STATE.format(_named(att["job_id"])))
            continue
        if job["state"] not in FINISHED:
            continue  # an earlier launch's dry run waits for its job too, so its records are kept
        att["job_state"], att["finished_at"] = job["state"], finish_time(job.get("finished_at"))
        att.setdefault("first_seen_finished", store.now())  # written once
        changed = True
        if not any(a.get("state") == "succeeded" for a in lanes):
            att["state"] = "lost" if any(not never_started(a, att["job_id"]) for a in lanes) else "withdrawn"
            continue
        try:
            _gather(family, att, lanes, stale)
        except Exception:  # noqa: BLE001  a record no check foresaw: fail this dry run, never the tick
            att.update(state="failed", problems=[RECORDS_UNREAD])
    if changed:
        write_meta(meta)
    return changed


def send(family: str, again: bool = False) -> str | None:
    """Send the family's next dry run; `again` records that a person sent it to end a hold. Returns the job
    id, or None, with nothing recorded, when Subfleet refused the run, raised instead of answering
    (`dispatch.submit`), or gave an id other than the one it gives a job run under this dry run's name
    (`dispatch.kept_job_id`): `show` passes the id to a command, so no other id is ever kept."""
    from . import dispatch

    meta = read_meta(family)
    attempt = max((a.get("attempt") or 0 for a in meta["attempts"]), default=0) + 1  # `last_again` reads the highest
    prompt_path().parent.mkdir(parents=True, exist_ok=True)
    prompt_path().write_text(PROMPT)
    cmd = command(family, attempt)
    proc, job_id = dispatch.submit(cmd)
    if proc is None:
        print(f"subfleet did not answer the {family} dry run: {dispatch.NO_ANSWER}")
        return None
    if proc.returncode != 0 or not job_id:
        print(f"subfleet refused the {family} dry run (rc {proc.returncode}): {proc.stderr[-400:]}")
        return None
    if dispatch.kept_job_id(job_id, cmd[cmd.index("-n") + 1]) is None:  # fixed wording: the id is never shown
        print(f"refusing to record the {family} dry run: {dispatch.OTHER_ID}")
        return None
    meta["attempts"].append({"attempt": attempt, "job_id": job_id, "command": cmd, "signature": signature(family),
                             "dispatched_at": store.now(), "state": "submitted"})  # fmt: skip
    if again:  # the dry runs still out keep counting toward a hold when their results come (`counted`)
        meta["attempts"][-1]["again"] = True
        meta["attempts"][-1]["open"] = [a["attempt"] for a in meta["attempts"][:-1]
                                        if a.get("state") in ("submitted", "review") and a.get("attempt") is not None]
    write_meta(meta)
    return job_id


def supplied(att: dict) -> dict:
    """The three fields of a dry run that Subfleet or a provider supplied and outputs/dryrun.json shows, each
    kept only when it reads as a job state Subfleet ends a job in, a finish time or a pinned model. `collect`
    and the audit store them checked; a record an earlier version stored unchecked gets the same check here."""
    from .collect import FINISHED

    state, model = att.get("job_state"), att.get("model_served")
    return {
        "job_state": state if isinstance(state, str) and state in FINISHED else None,
        "finished_at": finish_time(att.get("finished_at")),
        "model_served": model if isinstance(model, str) and model in (audit.CLAUDE_MODEL, audit.CODEX_MODEL) else None,
    }


# What outputs/dryrun.json shows of each dry run's own record, in order, and the kind of value each field takes
# (`public.field`); `supplied` gives the three fields Subfleet or a provider supplied.
PUBLIC_FIELDS = {"attempt": "count", "state": "state", "signature": "hex", "prompt_sha256": "hex", "job_state": None,
                 "finished_at": None, "problems": "problems", "tool_calls": "count", "model_served": None,
                 "attested": "flag", "canary": "flag", "prior_context_none": "flag", "prior_key": "prior_key",
                 "contaminated": "flag", "again": "flag", "open": "counts"}  # fmt: skip


def _shown_fields(att: dict) -> dict:
    """A dry run's own record as outputs/dryrun.json shows it (`PUBLIC_FIELDS`)."""
    from . import public

    out = {}
    for key, kind in PUBLIC_FIELDS.items():
        if kind == "state":
            out[key] = public.field(att.get(key), "one_of", public.ATTEMPT_STATES)
        elif kind == "problems":
            out[key] = public.problems(att.get(key))
        elif kind is not None:
            out[key] = public.field(att.get(key), kind)
    return {**{k: out.get(k) for k in PUBLIC_FIELDS}, **supplied(att)}


def write_public() -> None:
    """Write outputs/dryrun.json. Each field takes only what `public` allows: a fixed state or problem, a count, a
    flag, a hash, a key, or what `supplied` keeps; anything else, which only a record an earlier version wrote can
    hold, shows as `public.OLDER`, and the private record keeps it."""
    from . import public

    out = {}
    for fam in design.FAMILIES:
        out[fam] = {
            "standing": standing(fam),
            "signature": signature(fam),
            "attempts": [
                {"current": a.get("signature") == signature(fam),
                 "launch_shape": public.field(shape(fam, a), "hex"), "contexts_launched_otherwise": drifted(fam, a),
                 **_shown_fields(a)}  # fmt: skip
                for a in read_meta(fam)["attempts"]
            ],
        }
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (paths.OUTPUTS / "dryrun.json").write_text(json.dumps(out, indent=1) + "\n")


def main(family: str | None = None, again: bool = False, show=None) -> int:
    """Collect finished dry runs, then send one for each model that needs it."""
    from . import collect as collect_mod
    from . import dispatch

    show = show or collect_mod.show
    if again and not family:
        print("`--again` sends one model's next dry run: name it with `--family`")
        return 1
    with store.lock():
        problems = dispatch.sandbox_problems()  # the dry run sends no study text, so the stamp need not exist
        for fam in design.FAMILIES:
            if family and fam != family:
                continue
            collect(fam, show)
            s = standing(fam)
            if s == "review":
                print(f"holding {fam}: its dry run's prior_context awaits the blinded reading (cutoff flags)")
            elif s == "held" and not again:
                atts = read_meta(fam)["attempts"]
                last = last_again(atts)
                print(f"holding {fam}: its dry runs failed {MAX_FAILED} times, ended with no answer {MAX_LOST} "
                      f"times, one read as contaminated, or Subfleet launched later contexts differently from "
                      f"{MAX_DRIFTED} passed ones, since the last dry run sent with `--again`, or that dry run "
                      f"failed; read them in {folder() / fam} and send the next "
                      f"with `cutoff dryrun --family {fam} --again`")  # fmt: skip
                sig = signature(fam)
                holding = [a for a in (*(a for a in atts if a.get("signature") == sig),
                                       *(a for group in held_over(fam) for a in group)) if counted(a, last)]
                left = (c for a in holding if a["state"] == "passed" for c in launched_otherwise(fam, a))
                if moved := list(dict.fromkeys(left)):  # one context can leave two dry runs behind: name it once
                    print(f"{fam}: launched differently from a passed dry run: {', '.join(moved)} "
                          f"(their launch records sit under {store.contexts_dir()})")  # fmt: skip
            elif s == "due" or (s == "held" and again):
                last = last_again(read_meta(fam)["attempts"])
                if any(drifted(fam, a) for a in current(fam) if a["state"] == "passed" and counted(a, last)):
                    print(f"{fam}: Subfleet launched a later context differently from its passed dry run, "
                          "so it gets a new one")  # fmt: skip
                if problems:
                    for p in problems:
                        print("refusing to send a dry run:", p)
                elif job := send(fam, again=s == "held"):
                    print(f"sent the {fam} dry run: {job}")
            print(f"{fam} dry run: {standing(fam)}")
        write_public()
    return 0

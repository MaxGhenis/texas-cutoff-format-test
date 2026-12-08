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

A pass clears the model only when the dry run is bound (`bound`, fix run 8, C1). `send` reads what
Subfleet's policy names for the pin afresh before it builds the command and again once `subfleet run`
answers, and the record keeps the first reading (`policy`) and the signature built from it; when the two
readings differ, or either is None, the dry run is not bound. Subfleet resolves the pin only when a lane
launches, so at collection the answering lane's launch record must also show the model id and effort
that reading names (`launch_names`). Subfleet drops the environment variables a launch adds before it
writes that record, so the record never shows the policy's environment rule, and the dry run binds to
its model and effort only. A dry run recorded before fix run 8 keeps no reading and is not bound. A pass
that is not bound clears nothing, though it still counts toward the drift hold, and `cutoff tick` sends
a new dry run.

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
still out when the person sent it keeps counting when its result comes (`open`). A dry run read as
contaminated is cleared only by a later clean pass of its own launch: no older pass of that launch passes
it (`_clearing`, fix run 8, C2). `cutoff dryrun --again` refuses to send, with one fixed line and nothing
recorded, while the latest dry run sent with `--again` is still submitted (C4).

Before any of these rules, rule 0 (C3): when the model's record list is not valid (`record_fault`), the
model stands held, with one fixed line that names the fault and quotes nothing from the record, and
nothing is collected or sent for it. A valid list gives every dry run an attempt that is an integer of 1
or more, rising strictly in the list's order, an `open` list that names only earlier dry runs, an
`again` that is true, false or missing, and one of the six states. A record that does not read counts
as invalid: one that is not strict JSON (NaN, Infinity or a number too large for a float, at any depth,
fails, A3), not an object that names the model, or whose attempts are not a list of objects. `--again`
does not end this hold; a person repairs the record in the private store's `dryrun/` folder. Subfleet's
policy file reads by the same strict JSON (`_read_policy`), and one that does not read is None.

The dry-run answer reads as a study answer does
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
import math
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
STATES = ("submitted", "review", "passed", "failed", "lost", "withdrawn")
# Rule 0 (hold-spec.md, fix run 8, C3): each fault of a model's record list, named by one fixed line that quotes
# nothing from the record (`record_fault`), in the order the spec lists the conditions.
RECORD_UNREAD = "the file does not read as a JSON object for this model whose attempts are JSON objects"
RECORD_ATTEMPT = "a dry run's attempt is not an integer of 1 or more"
RECORD_ORDER = "the attempts do not rise strictly in the list's order"
RECORD_OPEN = "an open entry does not name the attempt of an earlier dry run"
RECORD_AGAIN = "an again value is not true, false or missing"
RECORD_STATE = "a state is not submitted, review, passed, failed, lost or withdrawn"
INVALID_LINE = "holding {family}: its dry-run record is invalid: {fault}; a person repairs {path} by hand"
AGAIN_INVALID = "refusing to send the {family} dry run with `--again`: its dry-run record is invalid"
AGAIN_OUT = "refusing to send the {family} dry run with `--again`: the last one sent with `--again` is still out"


def folder() -> object:
    return paths.PRIVATE / "dryrun"


def prompt_path() -> object:
    return folder() / "prompt.md"


def _not_json(token):
    raise ValueError(f"{token} is not JSON")


def _finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("a number too large for a float")
    return value


def _bounded(text: str) -> int:
    value = int(text)
    try:
        float(value)
    except OverflowError:
        raise ValueError("an integer too large for a float") from None
    return value


def strict_json(text: str):
    """JSON as RFC 8259 defines it: NaN, Infinity and -Infinity, and a number too large for a float, raise
    ValueError at any depth (fix run 8, A3), as does anything else that does not parse."""
    return json.loads(text, parse_constant=_not_json, parse_float=_finite, parse_int=_bounded)


def _attempt_number(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _list_fault(atts: list[dict]) -> str | None:
    """Rule 0's fault in a list of dry-run records, the first the spec lists, or None for a valid list: every attempt
    an integer of 1 or more (not true or false), rising strictly in the list's order, every `open` entry the attempt
    of an earlier dry run in the list (a missing or null `open` names none), every `again` true, false or missing,
    and every state one of `STATES`."""
    if not all(_attempt_number(a.get("attempt")) for a in atts):
        return RECORD_ATTEMPT
    if any(b["attempt"] <= a["attempt"] for a, b in zip(atts, atts[1:])):
        return RECORD_ORDER
    earlier: set[int] = set()
    for a in atts:
        opened = a.get("open")
        if opened is not None and not (isinstance(opened, list) and all(_attempt_number(k) and k in earlier for k in opened)):
            return RECORD_OPEN
        earlier.add(a["attempt"])
    if any("again" in a and not isinstance(a["again"], bool) for a in atts):
        return RECORD_AGAIN
    if any(a.get("state") not in STATES for a in atts):
        return RECORD_STATE
    return None


def _load(family: str) -> tuple[dict, str | None]:
    """The family's dry-run record and rule 0's fault in it, read once. The record reads only as strict JSON
    (`strict_json`) holding an object that names this model and lists its dry runs as objects; one that does not
    read, a folder or other file that is not a regular one included (never opened), gives `RECORD_UNREAD` and an
    empty list in its place, so no caller builds on it, and `main` collects and sends nothing for the model."""
    p = folder() / f"{family}.json"
    if not p.exists() and not p.is_symlink():
        return {"family": family, "attempts": []}, None
    try:
        meta = strict_json(p.read_text()) if p.is_file() else None
    except (OSError, ValueError, RecursionError):  # not UTF-8 included
        meta = None
    atts = meta.get("attempts") if isinstance(meta, dict) else None
    if not isinstance(atts, list) or meta.get("family") != family or not all(isinstance(a, dict) for a in atts):
        return {"family": family, "attempts": []}, RECORD_UNREAD
    return meta, _list_fault(atts)


def read_meta(family: str) -> dict:
    """The family's dry-run record (`_load`); a record that does not read gives no dry runs."""
    return _load(family)[0]


def record_fault(family: str) -> str | None:
    """Rule 0 (fix run 8, C3): the fixed line that names what makes the family's record list invalid, or None. While
    it stands the model stands `held`, `--again` does not end the hold and `cutoff dryrun --again` refuses to send; a
    person repairs the record in the private store's `dryrun/` folder."""
    return _load(family)[1]


def write_meta(meta: dict) -> None:
    store.write_atomic(folder() / f"{meta['family']}.json", json.dumps(meta, indent=1) + "\n")


def finish_time(value) -> str | None:
    """Subfleet's finish time for a job, kept only when it reads as one (`TIMESTAMP`, at most 40 characters):
    outputs/dryrun.json publishes it."""
    return value if isinstance(value, str) and len(value) <= 40 and TIMESTAMP.fullmatch(value) else None


_READINGS: list = []  # Subfleet's policy as `one_reading` read it, innermost last


def _read_policy() -> object:
    """Subfleet's policy file, parsed now as strict JSON (`strict_json`); None when it cannot be read, holds NaN,
    Infinity or a number too large for a float at any depth, or is not a regular file (never opened)."""
    path = paths.JOBS.parent / "policy.json"
    try:
        return strict_json(path.read_text()) if path.is_file() else None
    except (OSError, ValueError, RecursionError):
        return None


def _policy() -> object:
    """Subfleet's policy file, parsed (`_read_policy`), or the reading `one_reading` took; None when it cannot be read."""
    return _READINGS[-1] if _READINGS else _read_policy()


@contextlib.contextmanager
def one_reading():
    """Read Subfleet's policy once for everything inside, so a file rewritten partway through a dispatch
    cannot give `passed` one signature and `authorizing` another."""
    _READINGS.append(_policy())
    try:
        yield
    finally:
        _READINGS.pop()


def provider_policy(family: str, fresh: bool = False) -> dict | None:
    """What Subfleet's policy names for the family's pin before any launch: the model's provider, id and
    effort (the launch's `--model` or `-m` and its effort setting) and the policy's environment rule.
    The pin resolves as Subfleet resolves it: a model's name, a retired alias, or a model's id. Routing
    order, caps and lanes stay out. None when the policy cannot be read. `fresh` reads the file now, even
    inside `one_reading` (`send`)."""
    try:
        policy = _read_policy() if fresh else _policy()
        models, pin = policy["models"], design.PIN[family]
        name = pin if pin in models else (policy.get("retired") or {}).get(pin)
        if name not in models:
            name = next(k for k, m in models.items() if isinstance(m, dict) and m.get("id") == pin)
        return {"model": {k: models[name].get(k) for k in ("provider", "id", "effort")}, "env": policy.get("env")}
    except (KeyError, TypeError, AttributeError, StopIteration):  # `_policy` reads a file that will not parse as None
        return None


_NOW = object()


def signature(family: str, reading=_NOW) -> str:
    """A hash of what a dry run tries: the launch's arguments (all but the prompt's path, the job's
    name and its request id), the dry-run prompt, the folder's notes, and what Subfleet's policy names
    for the pin (`provider_policy`, or the `reading` given, as `send` gives the one it read before the
    command), with every object's keys in sorted order."""
    from . import build

    cmd = command(family, 1)
    own = {"-p", "-n", "--request-id"}
    argv = [x for i, x in enumerate(cmd) if x not in own and (i == 0 or cmd[i - 1] not in own)]
    tried = [argv, PROMPT, build.CANARY_TEXT, sorted(build.CANARY_FILES),
             provider_policy(family) if reading is _NOW else reading]  # fmt: skip
    return hashlib.sha256(json.dumps(tried, sort_keys=True).encode()).hexdigest()


def bound(att: dict) -> bool:
    """Whether a dry run is bound (fix run 8, C1): `send` read the same policy for the pin before the command and
    after Subfleet answered, and kept that reading (`policy`, `bound`), and its lane's launch record showed the
    model and effort the reading names (`_gather`, `launch_names`). A dry run recorded before fix run 8 has no
    reading and is not bound. A pass that is not bound clears nothing (`_clearing`)."""
    return att.get("bound") is True and isinstance(att.get("policy"), dict)


def launch_names(family: str, launch, reading) -> bool:
    """Whether a lane's launch record shows the model id and effort a policy reading (`provider_policy`) names, as
    Subfleet's adapters write them: Claude's `--model` and `--effort`, Codex's `-m` and its
    `model_reasoning_effort` setting, each once, read as the audit reads a launch (left to right, a valued flag
    taking the next argument). A reading with no effort needs none in the launch. The launch record never shows
    the policy's environment rule: Subfleet drops the variables a launch adds (`env_add`) before it writes
    launch.json, so a dry run binds to its model and effort only."""
    try:
        model, effort = reading["model"]["id"], reading["model"].get("effort") or None
    except (KeyError, TypeError, AttributeError):
        return False
    if not isinstance(launch, dict) or not isinstance(model, str):
        return False
    argv = audit._argv(launch)
    if family == "opus":
        args = audit._Launch(argv, audit.CLAUDE_BARE, audit.CLAUDE_VALUED | {"--effort"}, 1)
        models, efforts = args.values.get("--model", []), args.values.get("--effort", [])
    else:
        args = audit._Launch(argv, audit.CODEX_BARE, audit.CODEX_VALUED, 2)
        models = args.values.get("-m", [])
        efforts = [kv[1] for kv in args.config if len(kv) == 2 and audit._path(kv[0]) == ("model_reasoning_effort",)]
    return models == [model] and efforts == ([] if effort is None else [effort])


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


def _clearing(atts: list[dict], behind: list[bool]) -> list[dict]:
    """The dry runs that pass one launch by rule 3.2, in order: passed, sent `PROMPT` (`_counts`), bound (`bound`),
    not left behind (`behind`, beside each), and with no contaminated dry run of the launch sent after it (fix run
    8, C2: a contamination finding needs a fresh clean pass of its launch; an older pass no longer clears it)."""
    dirty = [a["attempt"] for a in atts if a.get("contaminated")]
    return [a for a, b in zip(atts, behind) if a["state"] == "passed" and _counts(a) and bound(a) and not b
            and not any(k > a["attempt"] for k in dirty)]  # fmt: skip


def authorizing(family: str) -> dict | None:
    """The dry run that clears the family's contexts while `standing` is `passed`: the latest current one that
    passes the launch by rule 3.2 (`_clearing`), or None. Dispatch asks only after `passed`, since a launch that
    the last try holds (`_rule`) can still have an older pass."""
    atts = current(family)
    cleared = _clearing(atts, [a["state"] == "passed" and drifted(family, a) > 0 for a in atts])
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
    was sent `PROMPT` (`_counts`), is bound (`bound`), that no later launch left behind, and after which no dry run of
    the launch was read as contaminated, passes the launch, whenever it was sent (`_clearing`). The hold's counts
    take only the dry runs that count toward a hold (`counted`), and every passed one among them that a later launch
    left behind counts toward the drift hold, bound or not and whatever prompt it was judged against: a change of the
    dry-run prompt changes the signature, and must not end a hold that only `--again` ends. Rule 0 (`record_fault`)
    comes first, so the list is valid here."""
    if again is not None and any(a.get("attempt") == again.get("attempt") and a["state"] == "failed" for a in atts):
        return "held"
    states = [a["state"] for a in atts]
    behind = [a["state"] == "passed" and drifted(family, a) > 0 for a in atts]
    if _clearing(atts, behind):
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
    is read once, so a file rewritten meanwhile cannot show the held launch as both current and not.
    Before all of this, rule 0: a record list that is not valid (`record_fault`) holds the model until a person
    repairs it, and `--again` does not end that hold."""
    meta, fault = _load(family)
    if fault:
        return "held"
    atts = meta["attempts"]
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
                text = folder() / fam / f"a{att.get('attempt')}" / "prior_context.txt"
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
    """Copy the answering lane's records into the private store and judge them. The dry run stays bound (`bound`)
    only when that lane's launch record shows the model and effort its policy reading names (`launch_names`), so a
    policy that changed between `subfleet run` answering and the lane's launch leaves it unbound (fix run 8, C1)."""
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
    try:
        launch = strict_json((dest / "launch.json").read_text())
    except (OSError, ValueError, RecursionError):
        launch = None
    att["bound"] = bound(att) and launch_names(family, launch, att.get("policy"))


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
    (`dispatch.kept_job_id`): `show` passes the id to a command, so no other id is ever kept. It reads what
    Subfleet's policy names for the pin (`provider_policy`) afresh before it builds the command and again once
    `subfleet run` answers. The record keeps the first reading (`policy`), the signature built from it, and
    `bound` false when the two readings differ or either is None (fix run 8, C1)."""
    from . import dispatch

    meta = read_meta(family)
    attempt = max((a.get("attempt") or 0 for a in meta["attempts"]), default=0) + 1  # `last_again` reads the highest
    prompt_path().parent.mkdir(parents=True, exist_ok=True)
    prompt_path().write_text(PROMPT)
    reading = provider_policy(family, fresh=True)  # what the command is sent under
    cmd = command(family, attempt)
    sig = signature(family, reading)
    proc, job_id = dispatch.submit(cmd)
    after = provider_policy(family, fresh=True)  # what the policy names once Subfleet has answered
    if proc is None:
        print(f"subfleet did not answer the {family} dry run: {dispatch.NO_ANSWER}")
        return None
    if proc.returncode != 0 or not job_id:
        print(f"subfleet refused the {family} dry run (rc {proc.returncode}): {proc.stderr[-400:]}")
        return None
    if dispatch.kept_job_id(job_id, cmd[cmd.index("-n") + 1]) is None:  # fixed wording: the id is never shown
        print(f"refusing to record the {family} dry run: {dispatch.OTHER_ID}")
        return None
    meta["attempts"].append({"attempt": attempt, "job_id": job_id, "command": cmd, "signature": sig, "policy": reading,
                             "bound": reading is not None and reading == after, "dispatched_at": store.now(),
                             "state": "submitted"})  # fmt: skip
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
                 "contaminated": "flag", "again": "flag", "open": "counts", "bound": "flag"}  # fmt: skip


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
    hold, shows as `public.OLDER`, and the private record keeps it. A record list that is not valid shows rule 0's
    fixed line (`record_fault`) and no count of contexts, which only a valid list gives."""
    from . import public

    out = {}
    for fam in design.FAMILIES:
        meta, fault = _load(fam)
        sig = signature(fam)
        out[fam] = {
            "standing": standing(fam),
            "signature": sig,
            "record_fault": fault,
            "attempts": [
                {"current": a.get("signature") == sig,
                 "launch_shape": public.field(shape(fam, a), "hex"),
                 "contexts_launched_otherwise": None if fault else drifted(fam, a), **_shown_fields(a)}  # fmt: skip
                for a in meta["attempts"]
            ],
        }
    paths.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (paths.OUTPUTS / "dryrun.json").write_text(json.dumps(out, indent=1) + "\n")


def main(family: str | None = None, again: bool = False, show=None) -> int:
    """Collect finished dry runs, then send one for each model that needs it. A model whose record list is not valid
    (rule 0, `record_fault`) gets one fixed line, and nothing is collected or sent for it until a person repairs
    the record. `--again` refuses to send, with one fixed line, recording nothing and returning 1, while that
    record stands invalid, or while the latest dry run sent with `--again` is still submitted (fix run 8, C4)."""
    from . import collect as collect_mod
    from . import dispatch

    show = show or collect_mod.show
    if again and not family:
        print("`--again` sends one model's next dry run: name it with `--family`")
        return 1
    refused = False
    with store.lock():
        problems = dispatch.sandbox_problems()  # the dry run sends no study text, so the stamp need not exist
        for fam in design.FAMILIES:
            if family and fam != family:
                continue
            if fault := record_fault(fam):
                print(INVALID_LINE.format(family=fam, fault=fault, path=folder() / f"{fam}.json"))
                if again:
                    print(AGAIN_INVALID.format(family=fam))
                    refused = True
                print(f"{fam} dry run: held")
                continue
            collect(fam, show)
            s = standing(fam)
            last = last_again(read_meta(fam)["attempts"])
            out = again and last is not None and last["state"] == "submitted"
            if out:  # the last try is still out: it ends before a person sends another
                print(AGAIN_OUT.format(family=fam))
                refused = True
            if s == "review":
                print(f"holding {fam}: its dry run's prior_context awaits the blinded reading (cutoff flags)")
            elif s == "held" and (not again or out):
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
    return 1 if refused else 0

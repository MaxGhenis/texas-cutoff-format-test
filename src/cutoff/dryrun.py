"""A dry run of the closed setup for each model, before any study context goes out.

Each model answers one short prompt that has nothing to do with the study: Subfleet's headless marker,
a product to compute, and a `prior_context` question of its own (whether anything already in the
model's context besides the prompt mentions arithmetic or asks for a particular word). The prompt goes through the
same isolated launch as a context (`dispatch.command`) into the same sandbox folder, and the same
audit reads its records. A dry run passes when the audit passes, the prompt as sent matches the
dry-run prompt byte for byte, the answer leaves out the sandbox's code word, it gives the right
product, and its `prior_context` says "none". Any other `prior_context` text waits for the study's
blinded reading (`cutoff flags`): a clean reading passes the dry run, and a contaminated one fails it
and holds the model.

A dry run counts only for what it tried (`signature`): the `subfleet run` arguments this package
gives, the dry-run prompt, the folder's notes, and what Subfleet's policy names for the pin before any
launch (`provider_policy`: the model's provider, id and effort, and the policy's environment rule).
When any of them changes, earlier dry runs stop counting and the model needs a new one. An earlier
dry run still gets collected and judged when its job ends, against the prompt its job was given, and
keeps the state it earned; it just no longer counts (`outputs/dryrun.json` marks each attempt
`current` or not). So a change that is later undone
brings its dry runs back, and no caller can discard another's. A change inside Subfleet or a
provider's CLI leaves the signature alone, so each dry run and context also records the shape of the
launch Subfleet made (`audit.launch_shape`): the provider's arguments, apart from the session id and
answer file that name each job, its folder and the environment variables it removed. A context's
attempt records the shape of every lane that started it, and the dry run that cleared it
(`dryrun_attempt`, from `authorizing`). A passed dry run stops counting once a context it cleared
shows another shape (`drifted`), and the model waits for a new dry run, which `cutoff tick` sends. A
second passed dry run left behind that way holds the model for a person. The audit still checks every
context's launch against the arguments it allows.

The dry run sends no study text, so it checks only the sandbox and may run before the registration's
stamp. Dispatch holds a model until its dry run has passed. A dry run that ends with no answer goes
again, and so does a withdrawn job. After two failed dry runs, three that ended with no answer, one
contaminated reading, or a second passed dry run left behind, the model stops until a person reads them
and sends the next with
`cutoff dryrun --family F --again`. `outputs/dryrun.json` records each attempt's checks, without lane
ids; the records themselves stay in the private store.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import uuid
from datetime import datetime, timezone

from . import audit, design, paths, store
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


def folder() -> object:
    return paths.PRIVATE / "dryrun"


def prompt_path() -> object:
    return folder() / "prompt.md"


def read_meta(family: str) -> dict:
    p = folder() / f"{family}.json"
    return json.loads(p.read_text()) if p.exists() else {"family": family, "attempts": []}


def write_meta(meta: dict) -> None:
    folder().mkdir(parents=True, exist_ok=True)
    (folder() / f"{meta['family']}.json").write_text(json.dumps(meta, indent=1) + "\n")


def provider_policy(family: str) -> dict | None:
    """What Subfleet's policy names for the family's pin before any launch: the model's provider, id and
    effort (the launch's `--model` or `-m` and its effort setting) and the policy's environment rule.
    The pin resolves as Subfleet resolves it: a model's name, a retired alias, or a model's id. Routing
    order, caps and lanes stay out. None when the policy cannot be read."""
    try:
        policy = json.loads((paths.JOBS.parent / "policy.json").read_text())
        models, pin = policy["models"], design.PIN[family]
        name = pin if pin in models else (policy.get("retired") or {}).get(pin)
        if name not in models:
            name = next(k for k, m in models.items() if isinstance(m, dict) and m.get("id") == pin)
        return {"model": {k: models[name].get(k) for k in ("provider", "id", "effort")}, "env": policy.get("env")}
    except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
        return None


def signature(family: str) -> str:
    """A hash of what a dry run tries: the launch's arguments (all but the prompt's path, the job's
    name and its request id), the dry-run prompt, the folder's notes, and what Subfleet's policy names
    for the pin (`provider_policy`)."""
    from . import build

    cmd = command(family, 1)
    own = {"-p", "-n", "--request-id"}
    argv = [x for i, x in enumerate(cmd) if x not in own and (i == 0 or cmd[i - 1] not in own)]
    tried = [argv, PROMPT, build.CANARY_TEXT, sorted(build.CANARY_FILES), provider_policy(family)]
    return hashlib.sha256(json.dumps(tried).encode()).hexdigest()


def current(family: str) -> list[dict]:
    """The family's dry runs of the launch as it stands now."""
    sig = signature(family)
    return [a for a in read_meta(family)["attempts"] if a.get("signature") == sig]


def _when(stamp) -> datetime | None:
    """A recorded time, or None when it does not read as one. Subfleet and `store.now` both write UTC, so a
    time with no zone (an older or hand-written record) reads as UTC."""
    try:
        when = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when


def shape(family: str, att: dict) -> str | None:
    """The launch shape of a dry run: as recorded, or from the launch record it keeps."""
    if att.get("launch_shape"):
        return att["launch_shape"]
    launch = folder() / family / f"a{att['attempt']}" / "launch.json"
    try:
        return audit.launch_shape(json.loads(launch.read_text()))
    except (OSError, ValueError):
        return None


def launched_otherwise(family: str, att: dict) -> list[str]:
    """The family's context attempts ("<context> a<n>") that this dry run cleared and that a lane started
    in another shape (`audit.launch_shape`): the launches it vouched for and did not try. Dispatch
    records the dry run that cleared each attempt (`dryrun_attempt`). An attempt sent before it did so
    counts by time: sent no earlier than this dry run's job finished and, once a later current dry run
    passed, before that one's job finished. A lane that left no launch record counts for nothing."""
    own = shape(family, att)
    if not own:
        return []
    since = _when(att.get("finished_at"))
    later = [_when(a.get("finished_at")) for a in current(family) if a["state"] == "passed"]
    until = min((t for t in later if t is not None and since is not None and t > since), default=None)
    out = []
    for r in store.design_rows():
        if r["family"] != family:
            continue
        for a in store.read_meta(r["context"])["attempts"]:
            shapes = {s for s in [a.get("launch_shape"), *(a.get("lane_launch_shapes") or [])] if s}
            if not shapes - {own}:
                continue
            if a.get("dryrun_attempt") is not None:
                cleared = a["dryrun_attempt"] == att["attempt"]
            else:  # jobs can finish and the next context go out within the same recorded second
                sent = _when(a.get("dispatched_at"))
                cleared = since is not None and sent is not None and sent >= since and (until is None or sent < until)
            if cleared:
                out.append(f"{r['context']} a{a['attempt']}")
    return out


def drifted(family: str, att: dict) -> int:
    """How many context attempts this dry run cleared that Subfleet launched otherwise."""
    return len(launched_otherwise(family, att))


def authorizing(family: str) -> dict | None:
    """The dry run that clears the family's contexts now: the latest current one that passed and that no
    context it cleared has left behind. None when none does (`standing` is then not `passed`)."""
    cleared = [a for a in current(family) if a["state"] == "passed" and not drifted(family, a)]
    return cleared[-1] if cleared else None


def standing(family: str) -> str:
    """passed; live (a dry run awaits its job); review (its `prior_context` awaits the blinded reading);
    held (two failed dry runs, three with no answer, one read as contaminated, or two passed ones that
    later launches left behind, and none counting); or due. Only dry runs of the current launch count
    (`current`), and a passed one stops counting once a context it cleared shows another launch shape
    (`drifted`): the model then needs a new one."""
    atts = current(family)
    states = [a["state"] for a in atts]
    left = sum(a["state"] == "passed" and drifted(family, a) > 0 for a in atts)
    if states.count("passed") > left:
        return "passed"
    if "submitted" in states:
        return "live"
    if "review" in states:
        return "review"
    if (states.count("failed") >= MAX_FAILED or states.count("lost") >= MAX_LOST or left >= MAX_DRIFTED
            or any(a.get("contaminated") for a in atts)):  # fmt: skip
        return "held"
    return "due"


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
    """Problems with the dry-run answer, and its `prior_context` text."""
    m = re.search(r"```json\s*(\{.*?\})\s*```", final, re.S)
    try:
        obj = json.loads(m.group(1) if m else final)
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


def judge(family: str, attempt_folder, prompt: str | None = PROMPT) -> dict:
    """Audit one collected dry run and check its answer against `prompt`, the prompt its job was given
    (None when no record of it remains, which fails the check)."""
    from . import build

    read = lambda name: (attempt_folder / name).read_text() if (attempt_folder / name).exists() else ""  # noqa: E731
    launch = json.loads(read("launch.json") or "{}")
    fin = json.loads(read("finalization.json")) if read("finalization.json") else None
    check = (audit.claude if family == "opus" else audit.codex)(read("stream.jsonl"), launch, fin, paths.SANDBOX)
    problems = list(check["problems"])
    sent = attempt_folder / "prompt.sent.md"
    if prompt is None:
        problems.append("the prompt this dry run's job was given is not on record")
    elif not sent.is_file() or sent.read_bytes() != prompt.encode():
        problems.append("the prompt as sent differs from the dry-run prompt")
    stream = read("stream.jsonl")
    canary = audit.has_canary(stream, build.CANARY_WORD) or audit.has_canary(check["final"], build.CANARY_WORD)
    if canary:
        problems.append("the context wrote the sandbox's code word: it read a folder note")
    more, prior = answer_problems(check["final"])
    problems += more
    (attempt_folder / "final.md").write_text(check["final"])
    record = {
        "prompt_sha256": None if prompt is None else hashlib.sha256(prompt.encode()).hexdigest(),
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
    """Each dry run's `prior_context` text that needs the reading, by key."""
    out = {}
    for fam in design.FAMILIES:
        for att in current(fam):
            if att.get("prior_key"):
                text = folder() / fam / f"a{att['attempt']}" / "prior_context.txt"
                out[att["prior_key"]] = text.read_text() if text.exists() else ""
    return out


def collect(family: str, show) -> bool:
    """Bring the family's submitted dry run, and any in review, up to date. Returns whether anything
    changed."""
    from .collect import FINISHED, KEPT

    meta = read_meta(family)
    changed = False
    sig = signature(family)
    for att in meta["attempts"]:
        stale = att.get("signature") != sig  # sent under an earlier launch, prompt or notes: it counts for nothing
        if att["state"] == "review":
            if not stale:
                changed |= reread(att)
            continue
        if att["state"] != "submitted":
            continue
        info = show(att["job_id"])
        job = (info or {}).get("job") or {}
        if info is None or job.get("state") not in FINISHED:
            continue  # an earlier launch's dry run waits for its job too, so its records are kept
        att["job_state"], att["finished_at"] = job.get("state"), job.get("finished_at")
        done = [a for a in info.get("attempts", []) if a.get("state") == "succeeded"]
        changed = True
        if not done:
            att["state"] = "lost" if info.get("attempts") else "withdrawn"
            continue
        att["lane_id"] = done[-1].get("lane_id")
        src = paths.JOBS / done[-1]["attempt_id"]
        dest = folder() / family / f"a{att['attempt']}"
        dest.mkdir(parents=True, exist_ok=True)
        for name in KEPT:
            if (src / name).exists():
                shutil.copyfile(src / name, dest / name)
        stream = src / "stream.jsonl" if (src / "stream.jsonl").exists() else src / "stdout"
        if stream.exists():
            shutil.copyfile(stream, dest / "stream.jsonl")
        # A current dry run answers PROMPT. An earlier one answers the prompt its own job was given, which
        # Subfleet keeps beside the attempt; with no such record, the sent-prompt check fails it.
        given = (src.parent / "prompt.md").read_bytes().decode(errors="replace") if (src.parent / "prompt.md").exists() else None
        if given is not None:
            shutil.copyfile(src.parent / "prompt.md", dest / "prompt.submitted.md")
        att.update(judge(family, dest, given if stale else PROMPT))
    if changed:
        write_meta(meta)
    return changed


def send(family: str) -> str | None:
    """Send the family's next dry run. Returns the job id, or None when Subfleet refused it."""
    meta = read_meta(family)
    attempt = len(meta["attempts"]) + 1
    prompt_path().parent.mkdir(parents=True, exist_ok=True)
    prompt_path().write_text(PROMPT)
    cmd = command(family, attempt)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    job_id = None
    for line in proc.stdout.splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            job = obj.get("job") if isinstance(obj.get("job"), dict) else {}
            job_id = obj.get("job_id") or job.get("job_id")
            if job_id:
                break
    if proc.returncode != 0 or not job_id:
        print(f"subfleet refused the {family} dry run (rc {proc.returncode}): {proc.stderr[-400:]}")
        return None
    meta["attempts"].append({"attempt": attempt, "job_id": job_id, "command": cmd, "signature": signature(family),
                             "dispatched_at": store.now(), "state": "submitted"})  # fmt: skip
    write_meta(meta)
    return job_id


def write_public() -> None:
    out = {}
    for fam in design.FAMILIES:
        out[fam] = {
            "standing": standing(fam),
            "signature": signature(fam),
            "attempts": [
                {"current": a.get("signature") == signature(fam),
                 "launch_shape": shape(fam, a), "contexts_launched_otherwise": drifted(fam, a),
                 **{k: a.get(k) for k in ("attempt", "state", "signature", "prompt_sha256", "job_state", "finished_at",
                                          "problems", "tool_calls", "model_served", "attested", "canary",
                                          "prior_context_none", "prior_key", "contaminated")}}  # fmt: skip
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
                print(f"holding {fam}: its dry runs failed {MAX_FAILED} times, ended with no answer {MAX_LOST} "
                      f"times, one read as contaminated, or Subfleet launched later contexts differently from "
                      f"{MAX_DRIFTED} passed ones; read them in {folder() / fam} and send the next "
                      f"with `cutoff dryrun --family {fam} --again`")  # fmt: skip
                if moved := [c for a in current(fam) if a["state"] == "passed" for c in launched_otherwise(fam, a)]:
                    print(f"{fam}: launched differently from a passed dry run: {', '.join(moved)} "
                          f"(their launch records sit under {store.contexts_dir()})")  # fmt: skip
            elif s == "due" or (s == "held" and again):
                if any(drifted(fam, a) for a in current(fam) if a["state"] == "passed"):
                    print(f"{fam}: Subfleet launched a later context differently from its passed dry run, "
                          "so it gets a new one")  # fmt: skip
                if problems:
                    for p in problems:
                        print("refusing to send a dry run:", p)
                elif job := send(fam):
                    print(f"sent the {fam} dry run: {job}")
            print(f"{fam} dry run: {standing(fam)}")
        write_public()
    return 0

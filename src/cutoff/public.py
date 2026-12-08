"""What the public files may hold. Every field that moves from the private store into `outputs/attempts.csv`,
`outputs/answers.csv`, `outputs/dryrun.json` or `review/prior_context.csv` takes only a string this package defines:
a fixed problem (`problem`, from the templates below), a fixed state, decision or reason code, a count, a hash, an id
or time in Subfleet's form, or a model id the audit pins (`field`). Anything else, which only a record an earlier
version wrote can hold, becomes `OLDER`: the field held text in an older form, and the private record keeps it.

Each problem template names the values it fills in, and each value comes from a fixed set or is a count: `{N}` a
count in ASCII digits, `{SHOWN}` the kind and size of a value a model wrote (`response._shown`), `{MODEL}` a pinned
model, `{FLAG}` an argument the audit knows, and so on (`_fills`). A test reads every place the package writes a
problem and checks that each one has its template here, so a new problem never reaches a public file as `OLDER`
unnoticed."""

from __future__ import annotations

import re
from functools import cache

OLDER = "older-form-kept-privately"

# The audit's problems, as audit.py writes them.
AUDIT = (
    "launch: the record is not a JSON object",
    "finalization: the record is not a JSON object",
    "launch: model is not {MODEL}",
    "launch: {N} tool(s) beyond the three file-reading tools",
    "launch: setting sources are not empty",
    "launch: {FLAG} missing",
    "launch: not in plan mode",
    "launch: {N} argument(s) the audit does not know",
    "launch: {FLAG} appears {N} times",
    "launch: the allowed tools go beyond the three file-reading tools",
    "launch: --settings holds more than environment variables",
    "launch: --settings sets {N} environment variable(s) beyond Subfleet's watchdog",
    "launch: --mcp-config names a server",
    "launch: --add-dir names a folder other than the sandbox",
    "launch: the working folder is not the sandbox",
    "stream: {N} line(s) that do not read as one JSON object",
    "stream: {N} init events",
    "stream: an assistant, user, result or stream event before init",
    "stream: {N} user event(s)",
    "stream: assistant messages carry more than one message id",
    "stream: init does not name {MODEL}",
    "stream: init lists {N} tool(s) beyond the three file-reading tools",
    "stream: init lists {N} MCP server(s)",
    "stream: init's working folder is not the sandbox",
    "stream: assistant messages have another model or no model named",
    "the context called {N} tool(s)",
    "stream: {N} result events, or the result is not a success",
    "stream: usage does not list only {MODEL}",
    "stream: the result does not give 1 as its number of turns",
    "stream: the result is not the last event",
    "finalization: the attestation is not a JSON object",
    "finalization: no attestation for {MODEL}",
    "launch: effort is not {EFFORT}",
    "launch: the sandbox is not read-only",
    "launch: {N} configuration key(s) set more than once",
    "launch: {N} configuration key(s) overlap another key's path",
    "launch: {N} setting(s) beyond a feature switched off and the five the audit names",
    "launch: --output-last-message is not an absolute path outside the sandbox",
    "stream: {N} event(s) of a type Codex does not document or with no item object",
    "stream: not exactly one thread",
    "stream: an event comes before the thread starts",
    "stream: a turn starts before the thread",
    "stream: an event follows the turn's completion",
    "the context called tools or raised errors: {N} kind(s) of item beyond messages, reasoning and to-do notes",
    "stream: {N} error event(s) beyond Codex's reconnecting notice",
    "finalization: the outcome is not a JSON object",
    "finalization: outcome is not ok",
)
# Why a Codex turn did not finish cleanly (`audit.codex_final`); the audit writes each after "stream: ".
CODEX_WHY = ("turns: {N} started, {N} completed, {N} failed, last {TURN}", "no completed agent message with text")
# The answer check's problems (`response.py`); a judge writes each after "answer: ".
RESPONSE = (
    "the answer must be an object with a 'nodes' object",
    "{WHERE}: {N} key(s) the template lacks",
    "forecaster.prior_context: required; describe anything beyond the brief, or write 'none'",
    "forecaster.{FIELD}: must be text, got {SHOWN}",
    "{Q}: missing, or 'forecasts' missing",
    "{Q}[{KEY}]: missing",
    "{QK}: p must be a probability from 0 to 1, got {SHOWN}",
    "{QK}: quantiles {QKEYS} must all be numbers; {MISSING} are not",
    "{QK}: quantiles must not decrease; {N} of {N} steps do",
    "{QK}: quantiles must lie in [{LO}, {HI}]; {N} of {N} do not",
    "{Q}.reasoning: must be text, got {SHOWN}",
    "{Q}.sources: must be a list of text, got {SHOWN}",
    "scenario: missing; restate Hinojosa's share and the winner",
    "scenario.hinojosa_share: {SHOWN} is not the assigned {CELL}",
    "scenario.winner: {SHOWN} is not {NAME}'s surname or full name",
    "the answer's JSON nests deeper than {DEPTH} levels",
    "the answer's JSON names a key twice in one object, {N} time(s)",
    "the answer's JSON holds NaN or an infinite number, {N} time(s)",
    "the answer's JSON does not parse at line {N}, column {N}",
    "the answer's JSON does not parse: a number has too many digits",
    "no JSON object found in the answer",
)
# A dry run's own answer problems (`dryrun.answer_problems`), and the judges' other problems.
JUDGES = (
    "answer: the answer's JSON nests too deeply to read",
    "answer: no JSON object",
    "answer: product {SHOWN}, not {PRODUCT}",
    "answer: prior_context holds no text",
    "answer: prior_context is not valid Unicode",
    "records: {RECORD} does not read as a JSON object",
    "the prompt as sent differs from the registered prompt",
    "the prompt as sent differs from the dry-run prompt",
    "the context wrote the sandbox's code word: it read a folder note",
    "prior_context: read as contaminated",
)
# The two wrappers: a judge writes each answer problem after "answer: ", and the audit each turn reason after "stream: ".
WRAPPERS = ("answer: {}", "stream: {}")

ATTEMPT_STATES = frozenset({"submitted", "review", "passed", "failed", "lost", "withdrawn"})
HEX64 = re.compile(r"[0-9a-f]{64}", re.ASCII)
# A reading key (`audit.prior_key`): its rubric and the text's SHA-256; a key filed before keys named their rubric has none.
PRIOR_KEY = re.compile(r"(?:(?:study|dryrun)-)?[0-9a-f]{64}", re.ASCII)
_PLACEHOLDER = re.compile(r"\{([A-Z]+)\}")
_LONGEST = 400  # no problem the package writes is longer


def _alt(values) -> str:
    return "(?:" + "|".join(re.escape(str(v)) for v in sorted(set(values), key=lambda v: (-len(str(v)), str(v)))) + ")"


def _dicts(spec, where: str = "") -> set[str]:
    """Each place in an answer template that holds an object, as `response._strays` names it."""
    out = {where} if where else set()
    for key, value in spec.items():
        if isinstance(value, dict):
            out |= _dicts(value, f"{where}.{key}" if where else key)
    return out


@cache
def _fills() -> dict[str, str]:
    """What each placeholder may stand for: a count, or one of a fixed set the package defines."""
    from . import audit, dryrun, response
    from .jump import CELLS, KEYS, QUESTIONS, SENATE_BOUNDS

    wheres = {"the answer"} | _dicts(response.template(KEYS))
    for key, cell in zip(KEYS, CELLS):
        wheres |= _dicts(response.template((key,), cell))
    q, key = _alt(QUESTIONS), _alt(KEYS)
    quantile = _alt(f"'{k}'" for k in response.QUANTILE_KEYS)
    flags = (*audit.CLAUDE_BARE, *audit.CLAUDE_VALUED, *audit.CODEX_BARE, *audit.CODEX_VALUED, *audit.CODEX_FLAGS)
    lo, hi = SENATE_BOUNDS
    return {
        "N": r"\d{1,12}",
        "SHOWN": r"(?:None|True|False|a number|a string of \d{1,12} characters|a (?:list|dict) of \d{1,12} items)",
        "WHERE": _alt(wheres),
        "Q": q,
        "KEY": key,
        "QK": rf"{q}\[{key}\]",
        "FIELD": _alt(("model", "notes")),
        "QKEYS": re.escape(str(list(response.QUANTILE_KEYS))),
        "MISSING": rf"\[{quantile}(?:, {quantile})*\]",
        "LO": re.escape(str(lo)),
        "HI": re.escape(str(hi)),
        "CELL": _alt(f"{c:g}" for c in CELLS),
        "NAME": _alt(name.title() for name in response.FIRST_NAMES),
        "FLAG": _alt(flags),
        "MODEL": _alt((audit.CLAUDE_MODEL, audit.CODEX_MODEL)),
        "EFFORT": re.escape(audit.CODEX_EFFORT),
        "TURN": _alt(("turn.started", "turn.completed", "turn.failed", "None")),
        "RECORD": _alt(("launch.json", "finalization.json")),
        "DEPTH": re.escape(str(response.MAX_DEPTH)),
        "PRODUCT": re.escape(str(dryrun.PRODUCT)),
    }


def _fixed() -> tuple[str, ...]:
    """The records problems collect and the dry run write as constants."""
    from . import collect, dryrun

    return (collect.MALFORMED, collect.NOT_UTF8, collect.AUDIT_PROBLEM, dryrun.JOB_RECORD, dryrun.RECORDS_UNREAD)


@cache
def _templates() -> tuple[str, ...]:
    """Every problem a public file may hold, as a template."""
    return (*AUDIT, *(f"stream: {why}" for why in CODEX_WHY), *(f"answer: {p}" for p in RESPONSE), *JUDGES,
            *(f.replace("{", "{{").replace("}", "}}") for f in _fixed()))  # fmt: skip


@cache
def _patterns() -> tuple[re.Pattern, ...]:
    fills = _fills()
    out = []
    for template in _templates():
        parts = _PLACEHOLDER.split(template.replace("{{", "\0").replace("}}", "\1"))
        text = "".join(fills[p] if i % 2 else re.escape(p.replace("\0", "{").replace("\1", "}")) for i, p in enumerate(parts))
        out.append(re.compile(text, re.ASCII))  # a count takes ASCII digits only
    return tuple(out)


def skeletons() -> dict[str, set[str]]:
    """Each template with every value it fills in written `{}`, as the code writes the problem: for the test that
    checks every place the package writes a problem has its template here."""
    def bare(template: str) -> str:
        return _PLACEHOLDER.sub("{}", template)

    problems = {bare(t) for t in (*AUDIT, *RESPONSE, *JUDGES)} | set(WRAPPERS) | set(_fixed())
    return {"problems": problems, "reasons": {bare(t) for t in CODEX_WHY}}


def problem(text) -> str:
    """`text` when it is a problem the package writes today; `OLDER` otherwise."""
    if isinstance(text, str) and len(text) <= _LONGEST and any(p.fullmatch(text) for p in _patterns()):
        return text
    return OLDER


def problems(values) -> list[str] | None:
    """A record's problems as a public file shows them: each one the package writes today as it is, and `OLDER`
    once, where the first of any others stood. None stays None."""
    if values is None:
        return None
    out: list[str] = []
    for text in values if isinstance(values, list) else [values]:
        shown = problem(text)
        if shown != OLDER or OLDER not in out:
            out.append(shown)
    return out


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def field(value, kind: str, allowed=()):
    """`value` as a public file may show it: None as None, and anything that reads as `kind` as it is; `OLDER`
    otherwise. Kinds: `count`, `counts` (a list of counts), `flag` (true or false), `hex` (a SHA-256), `prior_key`,
    `time` (Subfleet's form, with its zone), `model` (a pinned model id) and `one_of` (one of `allowed`)."""
    from . import audit, collect

    if value is None or value == OLDER:
        return value
    ok = {
        "count": lambda v: _count(v),
        "counts": lambda v: isinstance(v, list) and all(_count(x) for x in v),
        "flag": lambda v: isinstance(v, bool),
        "hex": lambda v: isinstance(v, str) and bool(HEX64.fullmatch(v)),
        "prior_key": lambda v: isinstance(v, str) and bool(PRIOR_KEY.fullmatch(v)),
        "time": lambda v: collect.timestamp(v) is not None,
        "model": lambda v: isinstance(v, str) and v in (audit.CLAUDE_MODEL, audit.CODEX_MODEL),
        "one_of": lambda v: isinstance(v, str) and v in allowed,
    }[kind](value)
    return value if ok else OLDER


def reading_row(row: dict) -> dict:
    """One row of the public reading file with each field as `field` allows it: a reading key, a decision, its
    fixed reason code, the reader (`collect.READER`) and the time it was filed."""
    from . import collect

    decision = field(row.get("decision"), "one_of", collect.REASON_CODES)
    reader = row.get("reader")
    return {
        "key": field(row.get("key"), "prior_key"),
        "decision": decision,
        "reason": field(row.get("reason"), "one_of", collect.REASON_CODES.get(decision, {})),
        "reader": reader if reader == OLDER or (isinstance(reader, str) and collect.READER.fullmatch(reader)) else OLDER,
        "read_at": field(row.get("read_at"), "time"),
    }

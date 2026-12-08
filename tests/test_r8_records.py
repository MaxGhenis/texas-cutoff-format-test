"""Fix run 8, records: an escaped code word fails both judges (A2); no record holding NaN or Infinity reads (A3); the
public files take only strings this package defines (B1); a restore counts only against the archive's manifest (B2);
a queue placeholder adds no lane (B3); one job and lane validator serves both collectors (B4); and a context known
finished before a dry run went out never leaves that dry run behind (B5). Every record here is MOCK; no test starts a
command."""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib
import inspect
import json
import os
import unicodedata

import pytest
from test_audit import CLAUDE_DEFECTS, CODEX_DEFECTS, claude_record, codex_record, stream
from test_bookkeeping import GRID, ROWS, archive_manifest, lane_tree, mock_prompt, registered_prompt  # noqa: F401  (a fixture)
from test_dryrun import dispatch_one, lanes, pass_dry_run, record  # noqa: F401  (lanes: a fixture)
from test_dryrun import lane_folder as write_lane
from test_r3_collect import JOB, copy_lane, fake, new_meta, ok, setup_archive, tick, verified
from test_response import answer, fenced

from cutoff import audit, collect, dispatch, dryrun, paths, response, store

STUDY = {fam: next(r for r in ROWS if r["family"] == fam and r["arm"] == "grid") for fam in ("opus", "sol")}
CANARY_PROBLEM = "the context wrote the sandbox's code word: it read a folder note"
RAW = "\\u0071uillwort-1110"  # the code word with its first letter written as a JSON escape: a backslash, then u0071
SIG = "0" * 64


def public():
    """The module that holds the public allowlist; importing it here lets this file load before it exists."""
    return importlib.import_module("cutoff.public")


def lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


@pytest.fixture
def all_prompts(monkeypatch):
    hashes = {r["prompt"]: hashlib.sha256(mock_prompt(r["prompt"]).encode()).hexdigest() for r in ROWS}
    monkeypatch.setattr(dispatch, "prompt_hashes", lambda: hashes)
    return hashes


# ----------------------------------------------------------------------------- A2. an escaped code word


def kept_lane(folder, family: str, final: str, sent: str, events=None, raw=None):
    """A complete lane's records with `final` as the answer; `events` edits the events and `raw` the stream's text."""
    rec = record(family, final)
    if events:
        events(rec["events"])
    text = stream(rec["events"])
    if raw:
        text = raw(text)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launch.json").write_text(json.dumps(rec["launch"]))
    (folder / "finalization.json").write_text(json.dumps(rec["fin"]))
    (folder / "stream.jsonl").write_text(text)
    (folder / "prompt.sent.md").write_text(sent)
    return folder


def judged(kind: str, family: str, final: str, events=None, raw=None) -> dict:
    """The record a study context's judge (`collect.judge`) or a dry run's (`dryrun.judge`) gives the lane."""
    if kind == "study":
        row = STUDY[family]
        folder = kept_lane(store.contexts_dir() / row["context"] / "a1", family, final, mock_prompt(row["prompt"]), events, raw)
        return collect.judge(row, folder)
    return dryrun.judge(family, kept_lane(dryrun.folder() / family / "a1", family, final, dryrun.PROMPT, events, raw))


def final_with(kind: str, note: str, extra: bool = False) -> str:
    """A clean answer whose `notes` (or, with `extra`, a key the template lacks, which the repair drops) holds `note`
    as written in the answer's JSON text."""
    if kind == "study":
        obj = answer()
        obj.setdefault("MOCKextra" if extra else "forecaster", {} if not extra else "QQANSQQ")
        if not extra:
            obj["forecaster"]["notes"] = "QQANSQQ"
        return fenced(obj).replace("QQANSQQ", note)
    return '```json\n{"product": 391, "prior_context": "none", "notes": "QQANSQQ"}\n```'.replace("QQANSQQ", note)


def earlier(family: str, text: str):
    """An event before the answer whose text is `text`: an assistant message (Opus) or a reasoning item (Sol)."""
    if family == "opus":
        event = {"type": "assistant", "message": {"model": audit.CLAUDE_MODEL, "content": [{"type": "text", "text": text}]}}
    else:
        event = {"type": "item.completed", "item": {"type": "reasoning", "text": text}}
    return lambda evs: evs.insert(1 if family == "opus" else 2, event)


KINDS = [(kind, fam) for kind in ("study", "dryrun") for fam in ("opus", "sol")]


@pytest.mark.parametrize("kind, family", KINDS)
def test_the_mock_lane_passes_with_a_plain_note(all_prompts, kind, family):
    rec = judged(kind, family, final_with(kind, "MOCK note"))
    assert rec["state"] == "passed" and rec["canary"] is False, rec["problems"]


@pytest.mark.parametrize("kind, family", KINDS)
def test_a_code_word_escaped_in_the_answer_fails_both_judges(all_prompts, kind, family):
    """Sol's replay: `\\u0071` for the first letter in `forecaster.notes` passed, and the decoded word went to answer.json."""
    final = final_with(kind, RAW)
    assert "quillwort" not in final.lower()
    rec = judged(kind, family, final)
    assert rec["state"] == "failed" and rec["canary"] is True and CANARY_PROBLEM in rec["problems"]


SIBLINGS = {
    # an earlier event's string, escaped in the stream's own JSON
    "an event's string": dict(events=lambda fam: earlier(fam, "MOCK: QQRAWQQ")),
    # a key, not a value
    "an event's key": dict(events=lambda fam: (lambda evs: evs[-1].setdefault("usage" if fam == "sol" else "modelUsage", {}).update(QQRAWQQ={}))),
    # a line the audit refuses: an object that names a key twice
    "a line that names a key twice": dict(events=lambda fam: earlier(fam, "QQDUPQQ"), dup=True),
    # an answer block quoted in an earlier message: escaped twice in the stream
    "an earlier message's JSON": dict(events=lambda fam: earlier(fam, 'MOCK draft: {"notes": "' + RAW + '"}')),
    # a stray quote before the escaped word, so the quotes pair up the other way
    "a stray quote before it": dict(final=lambda kind: 'A stray " quote, then {"notes": "' + RAW + '"}\n' + final_with(kind, "MOCK note")),
    # a key the template lacks, which the registered repair drops before the answer is checked
    "a key the repair drops": dict(final=lambda kind: final_with(kind, RAW, extra=True), study_only=True),
}  # fmt: skip


@pytest.mark.parametrize("case", SIBLINGS)
@pytest.mark.parametrize("kind, family", KINDS)
def test_a_code_word_escaped_anywhere_in_the_stream_or_the_answer_fails(all_prompts, kind, family, case):
    spec = SIBLINGS[case]
    if spec.get("study_only") and kind != "study":
        pytest.skip("a dry run's answer has no template to drop a key from")
    final = spec["final"](kind) if "final" in spec else final_with(kind, "MOCK note")

    def raw(text):
        text = text.replace("QQRAWQQ", RAW)
        if spec.get("dup"):
            text = text.replace('"text": "QQDUPQQ"', f'"text": "{RAW}", "text": "MOCK"')
        return text

    events = spec["events"](family) if "events" in spec else None
    rec = judged(kind, family, final, events=events, raw=raw)
    stream_text = (dryrun.folder() / family / "a1" / "stream.jsonl") if kind == "dryrun" else (
        store.contexts_dir() / STUDY[family]["context"] / "a1" / "stream.jsonl")  # fmt: skip
    assert "quillwort" not in stream_text.read_text().lower()  # nowhere written plainly
    assert rec["canary"] is True and rec["state"] == "failed" and CANARY_PROBLEM in rec["problems"], rec["problems"]


@pytest.mark.parametrize("text, found", [
    ("\\u0071uillwort-1110", True),  # the first letter escaped
    ("quill\\u0077ort", True),  # a letter inside
    ("\\u0051UILLWORT", True),  # an upper-case escape of an upper-case word
    ("\\\\u0071uillwort", True),  # a JSON text quoted inside a string: escaped twice
    ('{\\"notes\\": \\"\\\\u0071uillwort\\"}', True),  # an answer block inside a message, in the stream
    ("\\u0070uillwort", False),  # another letter
    ("\\u00", False),  # an escape cut short
    ("MOCK \\" + '"' + " text", False),
])  # fmt: skip
def test_the_canary_scan_decodes_every_escape_however_deep(text, found):
    assert collect.carries_canary(text) is found


def test_the_canary_scan_reads_a_long_stream_of_escaped_quotes_once():
    """A text with many escaped quotes in one string: each decoding pass reads it once."""
    text = '{"text": "' + '{\\"a\\": 1} ' * 200_000 + RAW + '"}\n'
    assert collect.carries_canary(text) and not collect.carries_canary(text.replace(RAW, "MOCK"))


# ------------------------------------------------------------------------- A3. NaN and Infinity never read


NON_JSON = [b'{"a": NaN}', b'{"a": [1, {"b": Infinity}]}', b'{"a": {"b": [-Infinity]}}', b"NaN",
            b'{"a": [1e999]}', b'{"a": {"b": -1e999}}']  # a number too large for a float reads as Infinity


@pytest.mark.parametrize("data", NON_JSON)
def test_a_record_holding_a_non_json_constant_reads_as_no_object(data):
    assert collect._object(data) is None


def with_nan(obj: dict) -> str:
    """`obj` as JSON with a NaN nested two levels down."""
    return json.dumps({**obj, "MOCK": [{"deep": "QQNANQQ"}]}).replace('"QQNANQQ"', "NaN")


@pytest.mark.parametrize("name", ["launch.json", "finalization.json"])
@pytest.mark.parametrize("kind, family", KINDS)
def test_a_kept_record_with_a_nested_nan_fails_both_judges(all_prompts, kind, family, name):
    final = final_with(kind, "MOCK note")
    row = STUDY[family]
    folder = (store.contexts_dir() / row["context"] / "a1") if kind == "study" else (dryrun.folder() / family / "a1")
    kept_lane(folder, family, final, mock_prompt(row["prompt"]) if kind == "study" else dryrun.PROMPT)
    (folder / name).write_text(with_nan(json.loads((folder / name).read_text())))
    rec = collect.judge(row, folder) if kind == "study" else dryrun.judge(family, folder)
    assert rec["state"] == "failed" and collect.RECORD_PROBLEM.format(name) in rec["problems"], rec["problems"]


def test_a_show_record_holding_nan_holds_with_the_fixed_line(monkeypatch, capsys):
    monkeypatch.setattr(collect.subprocess, "run", lambda cmd, **kw: collect.subprocess.CompletedProcess(
        cmd, 0, stdout='{"job": {"state": "succeeded", "n": [Infinity]}, "attempts": []}', stderr=""))  # fmt: skip
    assert collect.show(JOB) is None and lines(capsys) == [collect.HOLD_UNREAD.format(JOB)]


def test_archive_rows_holding_nan_are_no_archive(monkeypatch, registered_prompt, capsys):
    setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "rows.json"
    path.write_text(with_nan(json.loads(path.read_text())))
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [] and lines(capsys) == [collect.HOLD_UNKNOWN.format(JOB)]


def test_a_marker_holding_nan_reads_as_no_marker():
    marker = paths.PRIVATE / "restored" / JOB
    marker.parent.mkdir(parents=True)
    marker.write_text('{"state": "verified", "files": {"a1/launch.json": NaN}}')
    assert collect._marked(JOB) == {}


def passed_attempt_with_answer(answer_json: str, **fields) -> dict:
    folder = store.contexts_dir() / GRID["context"] / "a1"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "answer.json").write_text(answer_json)
    att = {"attempt": 1, "job_id": JOB, "state": "passed", "problems": [], "tool_calls": 0, "repairs": 1, **fields}
    store.write_meta({"context": GRID["context"], "attempts": [att]})
    return att


def an_answer_json() -> dict:
    obj = answer()
    parsed, repairs = response.read_answer(fenced(obj), *response.keys_for(GRID["arm"], GRID["cell"]))
    return {"values": parsed.values, "forecaster": parsed.forecaster, "scenario": None, "reasoning": parsed.reasoning,
            "repairs": repairs}  # fmt: skip


def test_a_private_answer_holding_nan_publishes_no_rows_and_says_so(capsys):
    """An earlier version kept a dropped key's NaN in the answer's repair record."""
    rec = an_answer_json()
    rec["repairs"] = [{"repair": "dropped_key", "where": "the answer", "key": "MOCK", "value": "QQNANQQ"}]
    passed_attempt_with_answer(json.dumps(rec).replace('"QQNANQQ"', "NaN"))
    n_answers, n_attempts = collect.write_tables()
    assert (n_answers, n_attempts) == (0, 1)
    assert lines(capsys) == [collect.ANSWER_UNREAD.format(GRID["context"], 1)]


def test_a_private_answer_holding_nan_stays_off_the_reading_sheet(capsys):
    rec = an_answer_json()
    rec["forecaster"]["prior_context"] = "MOCK: a text"
    rec["MOCK"] = "QQNANQQ"
    passed_attempt_with_answer(json.dumps(rec).replace('"QQNANQQ"', "-Infinity"), state="review",
                               prior_key=audit.prior_key("MOCK: a text", "study"))  # fmt: skip
    assert collect.flagged() == {}


def test_a_dry_runs_kept_launch_holding_nan_gives_no_shape():
    folder = dryrun.folder() / "opus" / "a1"
    folder.mkdir(parents=True)
    (folder / "launch.json").write_text(with_nan(claude_record()["launch"]))
    assert dryrun.shape("opus", {"attempt": 1}) is None


# ------------------------------------------------------------- B1. public files take only the package's strings


S_PATH = "/Users/MOCK-lane/QQLEGACYSENT/evidence.md"


def test_an_older_dry_run_problem_that_names_a_path_stays_private():
    """Sol's replay: an earlier audit's problem named a path, and outputs/dryrun.json copied it."""
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "failed", "signature": SIG, "job_id": "MOCK", "problems": [f"launch: --add-dir {S_PATH} is not the sandbox",
                                                                                            "launch: not in plan mode"]}]})  # fmt: skip
    dryrun.write_public()
    text = (paths.OUTPUTS / "dryrun.json").read_text()
    assert "QQLEGACYSENT" not in text
    assert json.loads(text)["opus"]["attempts"][0]["problems"] == [public().OLDER, "launch: not in plan mode"]
    assert "QQLEGACYSENT" in (dryrun.folder() / "opus.json").read_text()  # the private record keeps the text


def test_no_free_text_of_an_older_dry_run_record_reaches_the_public_record():
    S = {}

    def s(field):
        S[field] = f"QQ{len(S):02d}{field.replace('_', '')}SENT"
        return S[field]

    fields = ["state", "signature", "prompt_sha256", "job_state", "finished_at", "model_served", "launch_shape", "prior_key",
              "tool_calls", "attested", "canary", "prior_context_none", "contaminated", "again"]  # fmt: skip
    att = {"attempt": 1, "job_id": "MOCK", **{f: s(f) for f in fields}, "problems": [s("problem")], "open": [1, s("open")]}
    dryrun.write_meta({"family": "sol", "attempts": [att]})
    dryrun.write_public()
    text = (paths.OUTPUTS / "dryrun.json").read_text()
    assert not [v for v in S.values() if v in text]
    assert "QQ00stateSENT" in (dryrun.folder() / "sol.json").read_text()


def test_no_free_text_of_an_older_context_attempt_reaches_the_attempt_table():
    S = {}

    def s(field):
        S[field] = f"QQ{len(S):02d}{field.replace('_', '')}SENT"
        return S[field]

    fields = ["attempt", "state", "tool_calls", "model_served", "attested", "lead_sha256", "repairs", "prior_key", "canary",
              "dispatched_at", "finished_at", "job_id"]  # fmt: skip
    att = {**{f: s(f) for f in fields}, "problems": [f"stream: {S_PATH}", s("problem")]}
    store.write_meta({"context": GRID["context"], "attempts": [att]})
    collect.write_tables()
    text = (paths.OUTPUTS / "attempts.csv").read_text()
    assert "QQLEGACYSENT" not in text and not [v for v in S.values() if v in text]
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["problems"] == public().OLDER and row["state"] == public().OLDER


def test_an_older_answer_record_puts_no_free_text_in_the_answer_table():
    rec = an_answer_json()
    first = next(iter(rec["values"]))
    rec["values"][first]["QQKEYSENT"] = rec["values"][first].pop(next(iter(rec["values"][first])))
    passed_attempt_with_answer(json.dumps(rec))
    collect.write_tables()
    text = (paths.OUTPUTS / "answers.csv").read_text()
    assert "QQKEYSENT" not in text and public().OLDER in text


def test_an_older_answer_value_that_is_text_never_stops_the_table():
    rec = an_answer_json()
    binary = next(q for q in rec["values"] if q in ("ercot_pause_lifted", "special_session_data_centers"))
    key = next(iter(rec["values"][binary]))
    rec["values"][binary][key] = "QQVALSENT"
    passed_attempt_with_answer(json.dumps(rec))
    collect.write_tables()
    assert "QQVALSENT" not in (paths.OUTPUTS / "answers.csv").read_text()


def legacy_reading(row: dict) -> None:
    collect.PRIOR_REVIEW.parent.mkdir(parents=True, exist_ok=True)
    with collect.PRIOR_REVIEW.open("w") as f:
        w = csv.DictWriter(f, fieldnames=["key", "decision", "reason", "reader", "read_at"], lineterminator="\n")
        w.writeheader()
        w.writerow(row)


READER = f"{audit.CLAUDE_MODEL}, Subfleet job 20261207-120000-tcf-reader"


def file_a_new_reading(attempt: int = 1, text: str = "MOCK: another text") -> str:
    """A dry run whose prior_context waits for the reading, then a filing for it."""
    folder = dryrun.folder() / "opus" / f"a{attempt}"
    kept_lane(folder, "opus", '```json\n{"product": 391, "prior_context": "' + text + '"}\n```', dryrun.PROMPT)
    rec = dryrun.judge("opus", folder)
    meta = dryrun.read_meta("opus")
    meta["attempts"].append({"attempt": attempt, "job_id": "MOCK", "signature": dryrun.signature("opus"), **rec})
    dryrun.write_meta(meta)
    assert collect.decide(rec["prior_key"][:16], "clean", "MOCK: nothing about arithmetic", READER, code="unrelated") == 0
    return rec["prior_key"]


def test_a_new_reading_keeps_an_older_rows_free_text_out_of_the_public_file():
    """Sol's replay: filing a new reading rewrote the public file with an older row's quote in its reason."""
    legacy = hashlib.sha256(b"MOCK legacy text").hexdigest()
    old = {"key": legacy, "decision": "clean", "reason": "MOCK quote QQREASONSENT", "reader": "MOCK QQREADERSENT",
           "read_at": "QQTIMESENT"}  # fmt: skip
    legacy_reading(old)
    new = file_a_new_reading()
    text = collect.PRIOR_REVIEW.read_text()
    assert not [s for s in ("QQREASONSENT", "QQREADERSENT", "QQTIMESENT") if s in text]
    with collect.PRIOR_REVIEW.open() as f:
        rows = list(csv.DictReader(f))
    assert [(r["key"], r["decision"]) for r in rows] == [(legacy, "clean"), (new, "clean")]
    assert rows[0]["reason"] == rows[0]["reader"] == rows[0]["read_at"] == public().OLDER
    assert collect.prior_decisions() == {legacy: "clean", new: "clean"}  # the decisions stand
    private = paths.PRIVATE / "review" / "prior_context_older.csv"
    with private.open() as f:
        assert list(csv.DictReader(f)) == [old]  # the original text, kept privately once
    file_a_new_reading(attempt=2, text="MOCK: a third text")  # a second filing keeps the one private copy
    with private.open() as f:
        assert list(csv.DictReader(f)) == [old]
    assert "QQREASONSENT" not in collect.PRIOR_REVIEW.read_text()


def test_every_field_of_an_older_reading_row_stays_out_of_the_public_file():
    old = {"key": "QQKEYSENT", "decision": "QQDECSENT", "reason": "QQREASONSENT", "reader": "QQREADERSENT", "read_at": "QQTIMESENT"}
    legacy_reading(old)
    file_a_new_reading()
    text = collect.PRIOR_REVIEW.read_text()
    assert "SENT" not in text


def test_every_problem_the_audit_gives_today_passes_the_allowlist(all_prompts):
    import copy

    from test_audit import run

    seen = set()
    for kind, defects, make in (("claude", CLAUDE_DEFECTS, claude_record), ("codex", CODEX_DEFECTS, codex_record)):
        for change in defects.values():
            rec = copy.deepcopy(make())
            change(rec)
            seen.update(run(kind, rec)["problems"])
    seen.update(collect.judge(STUDY["opus"], kept_lane(store.contexts_dir() / "MOCK" / "a1", "opus", "no answer", "MOCK"))["problems"])
    assert seen and [p for p in seen if public().problem(p) != p] == []


# The places a problem is written in each module: `problems.append(x)`, `problems += [x]`, `ResponseError([x])`,
# `_object(value, x, problems)` and `problems=[x]`; and the reasons `codex_final` returns, which the audit sets after
# "stream: ".
def _problem_strings(module) -> tuple[set[str], set[str]]:
    tree = ast.parse(inspect.getsource(module))
    sites, reasons = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "append" \
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "problems":
            sites += node.args
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "ResponseError":
            sites += [e for a in node.args if isinstance(a, ast.List) for e in a.elts]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_object" and len(node.args) == 3:
            sites.append(node.args[1])
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "problems" \
                and isinstance(node.value, (ast.List, ast.ListComp)):
            sites += node.value.elts if isinstance(node.value, ast.List) else [node.value.elt]
        elif isinstance(node, ast.keyword) and node.arg == "problems" and isinstance(node.value, ast.List):
            sites += node.value.elts
        elif isinstance(node, ast.FunctionDef) and node.name == "codex_final":
            reasons += [r.value.elts[1] for r in ast.walk(node) if isinstance(r, ast.Return) and isinstance(r.value, ast.Tuple)]
    return {_skeleton(s) for s in sites if _skeleton(s)}, {_skeleton(r) for r in reasons if _skeleton(r)}


def _skeleton(node) -> str | None:
    """A problem's text with each value it fills in as {}; None for a name or call (checked by value elsewhere)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
    return None


# Wave 1's two audit wordings that audit-b replaces (fix run 8, wave 2). The allowlist holds the replacements, so
# until audit-b's emitter merges, the audit on a branch without it writes these two outside the allowlist.
WAVE_1_REPLACED = {"stream: an assistant, user or result event before init",
                   "stream: the result counts a number of turns other than 1"}  # fmt: skip


def _audit_writes_wave_1s_replaced_wordings() -> bool:
    return bool(_problem_strings(audit)[0] & WAVE_1_REPLACED)


@pytest.mark.parametrize("name", [
    pytest.param("audit", marks=pytest.mark.xfail(_audit_writes_wave_1s_replaced_wordings(), strict=True,
                                                  reason="auditb merges the emitter")),
    "response", "collect", "dryrun",
])  # fmt: skip
def test_every_problem_the_code_can_write_is_in_the_allowlist(name):
    """When a module gains a problem, the allowlist must gain its template, or the public files show it as older text."""
    module = importlib.import_module(f"cutoff.{name}")
    known = public().skeletons()
    sites, reasons = _problem_strings(module)
    assert sites - known["problems"] == set(), module.__name__
    assert reasons - known["reasons"] == set(), module.__name__


def test_every_fixed_records_problem_is_in_the_allowlist():
    pub = public()
    for name in ("MALFORMED", "NOT_UTF8", "AUDIT_PROBLEM"):
        assert pub.problem(getattr(collect, name)) == getattr(collect, name)
    for name in ("JOB_RECORD", "RECORDS_UNREAD"):
        assert pub.problem(getattr(dryrun, name)) == getattr(dryrun, name)
    for record_name in ("launch.json", "finalization.json"):
        assert pub.problem(collect.RECORD_PROBLEM.format(record_name)) == collect.RECORD_PROBLEM.format(record_name)


@pytest.mark.parametrize("text", [f"launch: {S_PATH} missing", "answer: product 'MOCK text', not 391", "the context called 3 tool(s) MOCK",
                                  "answer: scenario.winner: a string of 4 characters is not Smith's surname or full name",
                                  "launch: model is not claude-haiku-5-5", "stream: turns: 1 started, 1 completed, 0 failed, last MOCK", 7, None])  # fmt: skip
def test_a_problem_in_no_form_the_code_writes_becomes_the_older_form_code(text):
    assert public().problem(text) == public().OLDER


# ---------------------------------------------------------------- B2. a restore counts against the manifest


def test_a_restore_that_leaves_out_a_failed_lanes_launch_record_holds(monkeypatch, registered_prompt, capsys):
    """Sol's first replay: the restore copied a failed lane's folder, prompt, stream and finalization, not its drifted
    launch record; collection verified it and took the other lane's answer."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")])
    drifted = json.loads((kept / "launch.json").read_text())
    drifted["env_remove"] = ["MOCK_NEW_VARIABLE"]
    archive_manifest(JOB, {**lane_tree(kept, "a1", launch=json.dumps(drifted).encode()), **lane_tree(kept, "a2")})

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", skip=("launch.json",))
        copy_lane(kept, folder / "a2")
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and not verified()
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)] * 2 and calls == [JOB]


def test_a_restore_whose_stream_ends_at_a_whole_line_before_the_result_holds(monkeypatch, registered_prompt, capsys):
    """Sol's second replay: the answering lane's stream lost its result event, cut at a whole line."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        events = (folder / "a1" / "stream.jsonl").read_bytes().splitlines(keepends=True)
        (folder / "a1" / "stream.jsonl").write_bytes(b"".join(events[:-1]))
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and not verified()
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)] * 2 and calls == [JOB]


@pytest.mark.parametrize("name", ["launch.json", "stream.jsonl", "prompt.sent.md"])
def test_a_restore_that_brings_a_file_back_at_its_size_with_other_bytes_holds(monkeypatch, registered_prompt, name, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        path = folder / "a1" / name
        data = path.read_bytes()
        at = data.index(b"M") if b"M" in data else 0
        path.write_bytes(data[:at] + (b"N" if data[at:at + 1] != b"N" else b"O") + data[at + 1:])  # one byte, same size
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [JOB] and not verified()
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)]


def whole_restore(kept, *lanes_):
    def restore(folder, n, kw):
        for lane in lanes_:
            copy_lane(kept, folder / lane)
        return ok()

    return restore


@pytest.mark.parametrize("by_hand", [False, True])
def test_a_job_whose_archive_keeps_no_manifest_holds_with_a_fixed_line(monkeypatch, registered_prompt, by_hand, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    (paths.JOBS.parent / "archive" / JOB / "manifest.json").unlink()
    if by_hand:
        copy_lane(kept, paths.JOBS / JOB / "a1")
    calls = fake(monkeypatch, whole_restore(kept, "a1"))
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and calls == []
    assert lines(capsys) == [collect.HOLD_MANIFEST.format(JOB)] * 2


def manifest_cases():
    other = lambda m: m["trees"]["job"].update(original="/MOCK/elsewhere/" + JOB)  # noqa: E731
    return {
        "not JSON": "{",
        "a list": "[]",
        "schema 2": lambda m: m.update(schema=2),
        "schema true": lambda m: m.update(schema=True),
        "another job": lambda m: m.update(job_id="20261114-123739-tcf-mock-a2"),
        "the job's folder elsewhere": other,
        "another folder name": lambda m: m["trees"]["job"].update(original=str(paths.JOBS / "20261114-123739-tcf-mock-a2")),
        "a relative folder": lambda m: m["trees"]["job"].update(original=f"jobs/{JOB}"),
        "no job tree": lambda m: m["trees"].pop("job"),
        "entries not a list": lambda m: m["trees"]["job"].update(entries={}),
        "an entry that climbs": lambda m: m["trees"]["job"]["entries"].append({"p": "../outside", "sig": {"t": "d"}}),
        "an absolute entry": lambda m: m["trees"]["job"]["entries"].append({"p": "/MOCK/a1", "sig": {"t": "d"}}),
        "a file with no hash": lambda m: m["trees"]["job"]["entries"][-1].pop("sha256"),
        "a size that is text": lambda m: m["trees"]["job"]["entries"][-1].update(size="12"),
        "no root folder": lambda m: m["trees"]["job"].update(entries=m["trees"]["job"]["entries"][1:]),
        "a NaN deep inside": "nan",
    }


@pytest.mark.parametrize("case", manifest_cases())
def test_a_manifest_that_does_not_read_holds_and_starts_no_restore(monkeypatch, registered_prompt, case, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "manifest.json"
    change = manifest_cases()[case]
    if change == "nan":
        path.write_text(path.read_text().replace('"store": "MOCK"', '"store": [NaN]', 1))
    elif isinstance(change, str):
        path.write_text(change)
    else:
        m = json.loads(path.read_text())
        change(m)
        path.write_text(json.dumps(m))
    copy_lane(kept, paths.JOBS / JOB / "a1")  # the job's files are back whole, by hand
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [] and lines(capsys) == [collect.HOLD_MANIFEST.format(JOB)]


def test_a_lane_the_rows_name_whose_folder_the_archive_never_held_counts_as_never_launched(monkeypatch, registered_prompt):
    """The manifest is the evidence the rows lack: a lane with no folder at archive time never wrote a launch record."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")], tree=None)
    archive_manifest(JOB, lane_tree(kept, "a2"))
    calls = fake(monkeypatch, whole_restore(kept, "a2"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB] and verified()
    assert len(meta["attempts"][0]["lane_launch_shapes"]) == 1


def test_a_record_collect_reads_that_the_archive_never_held_holds(monkeypatch, registered_prompt):
    """Lane a1 failed before it launched, so the archive holds its folder and no launch record."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")], tree=None)
    archive_manifest(JOB, {"a1": None, **lane_tree(kept, "a2")})
    (paths.JOBS / JOB / "a1").mkdir(parents=True)
    (paths.JOBS / JOB / "a1" / "launch.json").write_bytes((kept / "launch.json").read_bytes())
    copy_lane(kept, paths.JOBS / JOB / "a2")
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    assert not collect.restored(JOB, [{"attempt_id": f"{JOB}/a1", "state": "failed"}, {"attempt_id": f"{JOB}/a2", "state": "succeeded"}])
    (paths.JOBS / JOB / "a1" / "launch.json").unlink()
    assert collect.restored(JOB, [{"attempt_id": f"{JOB}/a1", "state": "failed"}, {"attempt_id": f"{JOB}/a2", "state": "succeeded"}])


def test_an_entry_retention_deleted_as_regenerable_need_not_come_back(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "manifest.json"
    m = json.loads(path.read_text())
    m["trees"]["job"]["entries"].append({"p": "a1/MOCK.pyc", "sig": {"t": "f"}, "regen": True})
    path.write_text(json.dumps(m))
    calls = fake(monkeypatch, whole_restore(kept, "a1"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB]


def alias_case(kind: str):
    """Another spelling of Subfleet's jobs folder, or None where this filesystem does not alias it."""
    if kind == "symlinked ancestor":
        link = paths.JOBS.parent / "jobs-link"
        link.symlink_to(paths.JOBS, target_is_directory=True)
        return link
    if kind == "case":
        other = paths.JOBS.parent / paths.JOBS.name.upper()
    else:
        other = paths.JOBS.parent / unicodedata.normalize("NFD", paths.JOBS.name)
    return other if other.exists() and os.path.samefile(other, paths.JOBS) else None


@pytest.mark.parametrize("kind", ["symlinked ancestor", "case", "NFD"])
def test_a_manifest_that_names_the_jobs_folder_by_an_alias_counts(monkeypatch, registered_prompt, kind):
    if kind == "NFD":
        monkeypatch.setattr(paths, "JOBS", paths.JOBS.parent / unicodedata.normalize("NFC", "jobs-é"))
    paths.JOBS.mkdir(parents=True, exist_ok=True)
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    alias = alias_case(kind)
    if alias is None:
        pytest.skip(f"this filesystem keeps no {kind} alias of a folder")
    archive_manifest(JOB, lane_tree(kept, "a1"), original=str(alias / JOB))
    calls = fake(monkeypatch, whole_restore(kept, "a1"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB]


def test_a_manifest_whose_folder_is_a_real_other_folder_holds(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    elsewhere = paths.JOBS.parent / "jobs-elsewhere"
    elsewhere.mkdir()
    archive_manifest(JOB, lane_tree(kept, "a1"), original=str(elsewhere / JOB))
    calls = fake(monkeypatch, whole_restore(kept, "a1"))
    assert tick(new_meta(registered_prompt)) == [False] and calls == []
    assert lines(capsys) == [collect.HOLD_MANIFEST.format(JOB)]


# --------------------------------------------------------------------------- B3. queue placeholders


def test_a_queued_placeholder_beside_a_clean_lane_adds_no_launch(lanes, monkeypatch):
    """Sol's replay: the context passed with an `unreadable` launch from the placeholder, and its model went due."""
    fam = "opus"
    own = pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    write_lane(fam, paths.JOBS / att["job_id"] / "a1", launch_changed=False)
    info = {"job": {"state": "succeeded", "finished_at": "2026-11-20T11:30:00Z"},
            "attempts": [{"attempt_id": None, "state": "queued"}, {"state": "succeeded", "attempt_id": f"{att['job_id']}/a1"}]}  # fmt: skip
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    collect.main()
    done = store.read_meta(row["context"])["attempts"][0]
    assert done["lane_launch_shapes"] == [own]  # the lane that ran shows the dry run's own launch, and nothing else
    assert dryrun.launched_otherwise(fam, dryrun.read_meta(fam)["attempts"][0]) == []
    assert dryrun.standing(fam) == "passed"


@pytest.mark.parametrize("state", ["queued", "reserved"])
def test_a_job_whose_rows_are_all_placeholders_is_withdrawn_in_both_collectors(monkeypatch, registered_prompt, state):
    """Sol's replay: a cancelled job with only a placeholder became `lost`, which counts toward the loss limits."""
    info = {"job": {"state": "cancelled"}, "attempts": [{"attempt_id": None, "state": state}, {"state": state}]}
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    assert meta["attempts"][0]["state"] == "withdrawn" and meta["attempts"][0]["lane_launch_shapes"] == []
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": JOB, "signature": dryrun.signature("opus"), "state": "submitted"}]})
    assert dryrun.collect("opus", lambda job_id: info)
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "withdrawn"


# Fix run 8, records-b (B3 widened): a row claims a start only by its start time. The last three rows had no
# `started_at` and counted as started by their state; with no lane named and no start time, a row never started
# (tests/test_r8b_recordsb.py), so each now carries one.
@pytest.mark.parametrize("row", [
    {"attempt_id": None, "state": "reserved", "started_at": "2026-11-20T11:00:00Z"},
    {"attempt_id": None, "state": "running", "started_at": "2026-11-20T11:00:00Z"},
    {"attempt_id": None, "state": "failed", "started_at": "2026-11-20T11:00:00Z"},
    {"state": "lost", "started_at": "2026-11-20T11:00:00Z"},
])  # fmt: skip
def test_a_row_with_no_lane_id_that_claims_a_start_still_fails_closed(monkeypatch, registered_prompt, row):
    info = {"job": {"state": "failed"}, "attempts": [row]}
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    assert meta["attempts"][0]["state"] == "lost" and meta["attempts"][0]["lane_launch_shapes"] == [collect.UNREADABLE]
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": JOB, "signature": dryrun.signature("opus"), "state": "submitted"}]})
    assert dryrun.collect("opus", lambda job_id: info)
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "lost"


# ------------------------------------------------------------------------- B4. one job and lane validator


def answering_job(kept, lanes_):
    copy_lane(kept, paths.JOBS / JOB / "a2")
    return {"job": {"state": "succeeded", "finished_at": "2026-11-20T11:30:00Z"},
            "attempts": [*lanes_, {"attempt_id": f"{JOB}/a2", "state": "succeeded"}]}  # fmt: skip


@pytest.mark.parametrize("lane", [
    {"attempt_id": f"{JOB}/a1", "state": ["failed"]},  # Sol's replay
    {"attempt_id": f"{JOB}/a1", "state": "MOCK"},
    {"attempt_id": f"{JOB}/a1"},
    {"attempt_id": f"{JOB}/a1", "state": 7},
    {"attempt_id": 1, "state": "failed"},
    {"attempt_id": None, "state": "queued", "started_at": "2026-11-20T11:00:00Z"},
])  # fmt: skip
def test_a_malformed_lane_row_fails_the_attempt_in_both_collectors(monkeypatch, registered_prompt, lane):
    kept = setup_archive([])
    info = answering_job(kept, [lane])
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    assert meta["attempts"][0]["state"] == "failed" and meta["attempts"][0]["problems"] == [collect.MALFORMED]
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": JOB, "signature": dryrun.signature("opus"), "state": "submitted"}]})
    assert dryrun.collect("opus", lambda job_id: info)
    att = dryrun.read_meta("opus")["attempts"][0]
    assert att["state"] == "failed" and att["problems"] == [dryrun.JOB_RECORD]


def test_every_subfleet_lane_state_and_a_placeholder_pass_the_validator(monkeypatch, registered_prompt):
    kept = setup_archive([])
    states = ["reserved", "starting", "running", "finalizing", "failed", "interrupted", "lost", "cancelled", "quarantined"]
    rows = [{"attempt_id": f"{JOB}/a{k + 3}", "state": s} for k, s in enumerate(states)] + [{"attempt_id": None, "state": "queued"}]
    info = answering_job(kept, rows)
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed", meta["attempts"][0].get("problems")


@pytest.mark.parametrize("info", [{}, {"job": None}, {"job": {}}, {"job": {"state": None}, "attempts": []},
                                  {"attempts": [{"attempt_id": None, "state": "queued"}]}])  # fmt: skip
def test_a_show_record_with_no_job_state_holds_with_a_fixed_line_every_tick(monkeypatch, registered_prompt, info, capsys):
    """Sol's replay: a successful `{}` left both paths submitted without a holding line."""
    meta = new_meta(registered_prompt)
    store.write_meta(meta)
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    for _ in range(2):
        assert collect.main() == 0
    assert store.read_meta(GRID["context"])["attempts"][0]["state"] == "submitted"
    assert [ln for ln in lines(capsys) if ln.startswith("holding")] == [collect.HOLD_NO_STATE.format(JOB)] * 2
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": JOB, "signature": dryrun.signature("opus"), "state": "submitted"}]})
    for _ in range(2):
        assert not dryrun.collect("opus", lambda job_id: info)
    assert dryrun.read_meta("opus")["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_NO_STATE.format(JOB)] * 2


# --------------------------------------------------------- B5. when collection first saw a job finished


ROW = next(r for r in ROWS if r["family"] == "opus")


def two_passes(ctx: dict) -> dict:
    """Dry run 1 cleared the context; dry run 2, of the same launch shape, went out at 13:00 and passed."""
    shape = "a" * 64
    dryrun.write_meta({"family": "opus", "attempts": [
        {"attempt": 1, "state": "passed", "signature": SIG, "launch_shape": shape, "dispatched_at": "2026-11-20T10:00:00Z",
         "finished_at": "2026-11-20T10:05:00Z"},
        {"attempt": 2, "state": "passed", "signature": SIG, "launch_shape": shape, "dispatched_at": "2026-11-20T13:00:00Z",
         "finished_at": "2026-11-20T13:05:00Z"}]})  # fmt: skip
    store.write_meta({"context": ROW["context"], "attempts": [
        {"attempt": 1, "state": "passed", "dryrun_attempt": 1, "launch_shape": shape, "lane_launch_shapes": [shape, collect.UNREADABLE],
         "dispatched_at": "2026-11-20T11:00:00Z", **ctx}]})  # fmt: skip
    return dryrun.read_meta("opus")["attempts"][1]


@pytest.mark.parametrize("ctx, left", [
    ({"first_seen_finished": "2026-11-20T12:00:00Z"}, False),  # first seen finished before dry run 2 went out
    ({"first_seen_finished": "2026-11-20T13:00:00Z"}, False),  # in the second it went out: a tick collects first
    ({"first_seen_finished": "2026-11-20T14:00:00Z"}, True),  # first seen finished after it went out: detected
    ({}, True),  # no time of any kind: fails closed, as before
    ({"finished_at": "2026-11-20T12:00:00Z"}, False),  # Subfleet's finish time, before dry run 2 finished
    ({"finished_at": "2026-11-20T14:00:00Z", "first_seen_finished": "2026-11-20T12:00:00Z"}, True),  # Subfleet's time first
])  # fmt: skip
def test_a_context_first_seen_finished_before_a_dry_run_went_out_never_leaves_it_behind(ctx, left):
    dry = two_passes(ctx)
    assert bool(dryrun.launched_otherwise("opus", dry)) == left


def test_an_undated_context_known_finished_before_the_next_dry_run_never_holds_its_model(lanes, monkeypatch):
    """Sol's replay: an old context with an unreadable launch and no kept finish time left every later pass behind."""
    fam = "opus"
    clock = ["2026-11-20T10:00:00Z"]
    monkeypatch.setattr(store, "now", lambda: clock[0])
    pass_dry_run(fam, "2026-11-20T10:05:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    monkeypatch.setattr(store, "now", lambda: clock[0])
    job = att["job_id"]
    write_lane(fam, paths.JOBS / job / "a2", launch_changed=False)
    (paths.JOBS / job / "a1").mkdir(parents=True)
    (paths.JOBS / job / "a1" / "launch.json").write_text("[1]")  # a lane whose launch record does not read
    info = {"job": {"state": "succeeded", "finished_at": "2026-11-20T11:30:00"},  # no zone: collect keeps no time
            "attempts": [{"state": "failed", "attempt_id": f"{job}/a1"}, {"state": "succeeded", "attempt_id": f"{job}/a2"}]}  # fmt: skip
    monkeypatch.setattr(collect, "show", lambda job_id: info if job_id == job else None)
    clock[0] = "2026-11-20T12:00:00Z"
    collect.main()
    done = store.read_meta(row["context"])["attempts"][0]
    assert done["finished_at"] is None and collect.UNREADABLE in done["lane_launch_shapes"]
    assert dryrun.standing(fam) == "due"  # the dry run that cleared it is left behind, as before
    clock[0] = "2026-11-20T13:00:00Z"
    pass_dry_run(fam, "2026-11-20T13:05:00Z")  # the next dry run goes out after the context was seen finished
    assert dryrun.launched_otherwise(fam, dryrun.read_meta(fam)["attempts"][1]) == []
    assert dryrun.standing(fam) == "passed"  # c97af94 left this pass behind too, and held the model


def test_collection_records_when_it_first_saw_each_job_finished_once(monkeypatch, registered_prompt):
    kept = setup_archive([])
    info = answering_job(kept, [])
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    monkeypatch.setattr(store, "now", lambda: "2026-11-20T12:00:00Z")
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["first_seen_finished"] == "2026-11-20T12:00:00Z"
    meta = new_meta(registered_prompt)
    meta["attempts"][0]["first_seen_finished"] = "2026-11-20T11:00:00Z"  # written once, never changed
    assert tick(meta) == [True] and meta["attempts"][0]["first_seen_finished"] == "2026-11-20T11:00:00Z"
    dryrun.write_meta({"family": "opus", "attempts": [{"attempt": 1, "job_id": JOB, "signature": dryrun.signature("opus"),
                                                       "dispatched_at": "2026-11-20T10:00:00Z", "state": "submitted"}]})  # fmt: skip
    running = {"job": {"state": "running"}, "attempts": []}
    assert not dryrun.collect("opus", lambda job_id: running)
    assert "first_seen_finished" not in dryrun.read_meta("opus")["attempts"][0]  # not seen finished yet
    assert dryrun.collect("opus", lambda job_id: {"job": {"state": "cancelled"}, "attempts": []})
    assert dryrun.read_meta("opus")["attempts"][0]["first_seen_finished"] == "2026-11-20T12:00:00Z"

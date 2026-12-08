"""Collect, round 7: a show record of another JSON type fails its attempt, and every other show that gives nothing
holds it with one fixed line; a restore counts only with every lane folder its rows name back; a verified or stopped
restore never runs again over its folder; a marker that cannot be read or written holds the job; the reading sheet
starts a line only at a line feed; and `cutoff replicates` takes the store's lock. Every record here is MOCK; no test
starts a command."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_bookkeeping import GRID, archive_manifest, lane_tree, registered_prompt  # noqa: F401  (a fixture)
from test_r3_collect import DEEP, JOB, JUDGED, copy_lane, fake, new_meta, ok, setup_archive, stopped, tick, verified

from cutoff import analysis, audit, cli, collect, dispatch, dryrun, paths, store

SUBFLEET_TEXT = "MOCK-SUBFLEET-TEXT"
NOT_OBJECTS = ["[1, 2]", '"MOCK"', "7", "null", "true", "[]"]
UNREAD = ["not json", "", "{", "[" * DEEP + "]" * DEEP]


def show_prints(monkeypatch, stdout=None, returncode=0, error=None):
    """A Subfleet whose `runs show` prints `stdout` and Subfleet's own text on stderr, or raises `error`."""

    def run(cmd, **kw):
        assert cmd[:3] == ["subfleet", "runs", "show"], cmd
        if error is not None:
            raise error
        return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=SUBFLEET_TEXT)

    monkeypatch.setattr(subprocess, "run", run)


def dry_run_submitted(family="opus", job=JOB):
    dryrun.write_meta({"family": family, "attempts": [
        {"attempt": 1, "job_id": job, "signature": dryrun.signature(family), "state": "submitted"}]})  # fmt: skip


def lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


# ------------------------------------------------------------------- C1. a show record of another JSON type


@pytest.mark.parametrize("stdout", NOT_OBJECTS)
def test_show_gives_back_json_that_is_not_an_object(monkeypatch, stdout):
    show_prints(monkeypatch, stdout)
    info = collect.show(JOB)
    assert info is not None and not isinstance(info, dict)


@pytest.mark.parametrize("stdout", NOT_OBJECTS)
def test_a_show_record_of_another_json_type_fails_the_context_attempt(monkeypatch, registered_prompt, stdout, capsys):
    show_prints(monkeypatch, stdout)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    assert meta["attempts"][0]["state"] == "failed" and meta["attempts"][0]["problems"] == [collect.MALFORMED]
    assert SUBFLEET_TEXT not in capsys.readouterr().out


@pytest.mark.parametrize("stdout", NOT_OBJECTS)
def test_a_show_record_of_another_json_type_fails_the_dry_run(monkeypatch, stdout):
    show_prints(monkeypatch, stdout)
    dry_run_submitted()
    assert dryrun.collect("opus", collect.show)
    att = dryrun.read_meta("opus")["attempts"][0]
    assert (att["state"], att["problems"]) == ("failed", [dryrun.JOB_RECORD])


ERRORS = {
    "nul": ValueError("embedded null byte"),
    "surrogate": UnicodeEncodeError("utf-8", "\ud800", 0, 1, "surrogates not allowed"),
    "not-utf8": UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    "no-subfleet": FileNotFoundError(2, "MOCK: no such file", "subfleet"),
    "oserror": OSError(24, "MOCK: too many open files"),
    "timeout": subprocess.TimeoutExpired(["subfleet"], 60),
}


@pytest.mark.parametrize("case", [*(f"stdout:{i}" for i in range(len(UNREAD))), *ERRORS])
def test_a_show_that_cannot_be_read_holds_with_one_fixed_line(monkeypatch, registered_prompt, case, capsys):
    if case.startswith("stdout:"):
        show_prints(monkeypatch, UNREAD[int(case[7:])] + ("" if case == "stdout:3" else SUBFLEET_TEXT))
    else:
        show_prints(monkeypatch, error=ERRORS[case])
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_UNREAD.format(JOB)] * 2
    dry_run_submitted()
    assert not dryrun.collect("opus", collect.show) and dryrun.read_meta("opus")["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_UNREAD.format(JOB)]


@pytest.mark.parametrize("job", ["MOCK\x00x", "MOCK\ud800x", "20261114-123739-tcf\x1b[2K", "MOCK-1"])
def test_a_hold_names_a_job_only_by_an_id_in_subfleets_form(monkeypatch, job, capsys):
    """The real subprocess.run raises on a NUL or a lone surrogate in an argument; the line never prints such an id."""
    show_prints(monkeypatch, error=ValueError("embedded null byte"))
    assert collect.show(job) is None
    assert lines(capsys) == [collect.HOLD_UNREAD.format(collect.UNNAMED)]


def test_a_dry_run_whose_id_breaks_the_command_holds_and_the_tick_goes_on(monkeypatch, capsys):
    show_prints(monkeypatch, error=ValueError("embedded null byte"))
    dry_run_submitted(job="MOCK\x00x")
    monkeypatch.setattr(dispatch, "sandbox_problems", lambda: ["MOCK: no send"])
    assert dryrun.main(family="opus") == 0
    out = lines(capsys)
    assert collect.HOLD_UNREAD.format(collect.UNNAMED) in out and "opus dry run: live" in out


# ---------------------------------------------------------- C2. a job Subfleet has no record of


@pytest.mark.parametrize("archive", [None, "MOCK", {"jobs": []}, {"jobs": 7, "attempts": []}])
def test_a_job_subfleet_has_no_record_of_holds_with_a_line_on_every_tick(monkeypatch, registered_prompt, archive, capsys):
    if archive is not None:
        (paths.JOBS.parent / "archive" / JOB).mkdir(parents=True)
        (paths.JOBS.parent / "archive" / JOB / "rows.json").write_text(json.dumps({"job_id": JOB, "rows": archive}))
    show_prints(monkeypatch, "", returncode=1)
    meta = new_meta(registered_prompt)
    assert tick(meta, 3) == [False] * 3 and meta["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_UNKNOWN.format(JOB)] * 3


def test_every_tick_names_the_held_job_of_a_model_in_its_pilot(monkeypatch, registered_prompt, capsys):
    show_prints(monkeypatch, "", returncode=1)
    store.write_meta(new_meta(registered_prompt))
    for _ in range(2):
        assert collect.main() == 0
        assert collect.HOLD_UNKNOWN.format(JOB) in lines(capsys)


@pytest.mark.parametrize("job", ["MOCK-1", "MOCK\x00x", 7])
def test_a_job_id_not_in_subfleets_form_that_subfleet_forgot_holds_with_a_line(monkeypatch, job, capsys):
    show_prints(monkeypatch, "", returncode=1)
    if isinstance(job, str):
        assert collect.show(job) is None
    assert collect.archived(job) is None
    assert set(lines(capsys)) == {collect.HOLD_UNKNOWN.format(collect.UNNAMED)}


def test_a_forgotten_dry_run_holds_with_a_line(monkeypatch, capsys):
    show_prints(monkeypatch, "", returncode=1)
    dry_run_submitted(job="MOCK-1")
    assert not dryrun.collect("opus", collect.show)
    assert lines(capsys) == [collect.HOLD_UNKNOWN.format(collect.UNNAMED)]


# ------------------------------------------------ C3. every lane folder the rows name must be back


def two_lanes(a1="drifted"):
    """Lane a1 launched in another shape and gave no answer; lane a2 answered. The archive's manifest lists a1 as it
    was archived: with the drifted launch record (`drifted`), with the answering lane's files (`plain`), or as an
    empty folder, a lane that failed before it launched (`empty`)."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")])
    drifted = json.loads((kept / "launch.json").read_text())
    drifted["env_remove"] = ["MOCK_NEW_VARIABLE"]
    lane = {"drifted": lambda: lane_tree(kept, "a1", launch=json.dumps(drifted).encode()),
            "plain": lambda: lane_tree(kept, "a1"), "empty": lambda: {"a1": None}}[a1]()  # fmt: skip
    archive_manifest(JOB, {**lane, **lane_tree(kept, "a2")})
    return kept, drifted


def test_a_restore_that_leaves_out_a_lane_folder_the_rows_name_holds(monkeypatch, registered_prompt, capsys):
    kept, drifted = two_lanes()

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a2")
        if n > 1:
            copy_lane(kept, folder / "a1", launch=drifted)
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and not verified()
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)] * 2
    shutil.rmtree(paths.JOBS / JOB)  # a person clears the folder
    assert tick(meta) == [True] and calls == [JOB] * 2
    full = {audit.launch_shape(json.loads((kept / "launch.json").read_text())), audit.launch_shape(drifted)}
    att = meta["attempts"][0]
    assert att["state"] == "passed" and set(att["lane_launch_shapes"]) == full


@pytest.mark.parametrize("lane_state", ["failed", "lost", "cancelled", "running"])
@pytest.mark.parametrize("how", ["missing", "a file"])
def test_a_restore_by_hand_without_a_named_lanes_folder_holds(monkeypatch, registered_prompt, lane_state, how, capsys):
    kept = setup_archive([(f"{JOB}/a1", lane_state), (f"{JOB}/a2", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a2")
    if how == "a file":
        (paths.JOBS / JOB / "a1").write_text("MOCK: a file, not a lane folder")
    assert not collect.restored(JOB, json.loads((paths.JOBS.parent / "archive" / JOB / "rows.json").read_text())["rows"]["attempts"])
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)]


def test_a_named_lane_folder_back_without_a_launch_record_still_counts(monkeypatch, registered_prompt):
    """The rows cannot tell a lane that failed before it launched from one that launched; the archive's manifest
    shows its folder held no launch record."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")])
    archive_manifest(JOB, {"a1": None, **lane_tree(kept, "a2")})
    (paths.JOBS / JOB / "a1").mkdir(parents=True)
    copy_lane(kept, paths.JOBS / JOB / "a2")
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed"
    assert len(meta["attempts"][0]["lane_launch_shapes"]) == 1


def test_a_row_that_names_no_lane_of_the_job_asks_for_no_folder(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a2", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "rows.json"
    data = json.loads(path.read_text())
    data["rows"]["attempts"].insert(0, {"job_id": JOB, "attempt_id": None, "state": "queued"})
    path.write_text(json.dumps(data))
    copy_lane(kept, paths.JOBS / JOB / "a2")
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    assert collect.restored(JOB, data["rows"]["attempts"])


# ------------------------------------------- C4. a verified or stopped restore never runs again over its folder


def restore_rc0_over_a_folder(monkeypatch, kept, lanes=("a1",)):
    """A Subfleet whose restore exits 0 over a folder that is there and writes nothing: no restore may run then."""
    calls = []

    def run(cmd, **kw):
        if cmd[:3] == ["subfleet", "runs", "show"]:
            return SimpleNamespace(returncode=1, stdout="", stderr=SUBFLEET_TEXT)
        assert cmd[:3] == ["subfleet", "retention", "restore"]
        calls.append(cmd[3])
        folder = paths.JOBS / cmd[3]
        if not folder.exists():
            for lane in lanes:
                copy_lane(kept, folder / lane)
        return ok()

    monkeypatch.setattr(subprocess, "run", run)
    return calls


@pytest.mark.parametrize("change", ["rewrite", "remove", "cut"])
@pytest.mark.parametrize("name", JUDGED)
def test_a_verified_restore_whose_file_changes_is_never_restored_again(monkeypatch, registered_prompt, change, name, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    calls = restore_rc0_over_a_folder(monkeypatch, kept)
    assert collect.show(JOB) is not None and verified() and calls == [JOB]
    marker = (paths.PRIVATE / "restored" / JOB).read_bytes()
    path = paths.JOBS / JOB / "a1" / name
    if change == "remove":
        path.unlink()
    elif change == "cut":
        path.write_bytes(path.read_bytes()[:-1])
    else:
        data = path.read_bytes()
        path.write_bytes(data.replace(b'"', b'"MOCK', 1) if name.endswith(".json") else data + b"MOCK\n")
    meta = new_meta(registered_prompt)
    assert tick(meta, 3) == [False] * 3 and meta["attempts"][0]["state"] == "submitted"
    assert calls == [JOB] and (paths.PRIVATE / "restored" / JOB).read_bytes() == marker
    assert lines(capsys) == [collect.HOLD_CHANGED.format(JOB)] * 3
    shutil.rmtree(paths.JOBS / JOB)  # a person clears the folder, and the next tick restores the job
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB] * 2


def test_a_verified_restore_whose_lane_folder_goes_holds(monkeypatch, registered_prompt, capsys):
    kept, drifted = two_lanes("plain")
    calls = restore_rc0_over_a_folder(monkeypatch, kept, lanes=("a1", "a2"))
    assert collect.show(JOB) is not None and verified()
    shutil.rmtree(paths.JOBS / JOB / "a1")
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and calls == [JOB]
    assert lines(capsys) == [collect.HOLD_CHANGED.format(JOB)] * 2


def test_a_verified_marker_counts_only_while_the_files_equal_it(monkeypatch, registered_prompt, capsys):
    """Lane a1's folder came back with no launch record, as for a lane that failed before it launched. A launch record
    that appears there later is a file the marker never verified."""
    kept, drifted = two_lanes("empty")

    def restore(folder, n, kw):
        (folder / "a1").mkdir(parents=True)
        copy_lane(kept, folder / "a2")
        return ok()

    calls = fake(monkeypatch, restore)
    assert collect.show(JOB) is not None and verified()
    (paths.JOBS / JOB / "a1" / "launch.json").write_text(json.dumps(drifted))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted" and calls == [JOB]
    assert lines(capsys) == [collect.HOLD_CHANGED.format(JOB)]


def test_a_stopped_restore_with_its_folder_there_is_never_restored_again(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", truncate="prompt.sent.md" if n == 1 else None)
        return stopped() if n == 1 else ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 3) == [False] * 3 and calls == [JOB]
    assert lines(capsys) == [collect.HOLD_STOPPED.format(JOB)] * 3
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB] * 2


# ------------------------------------------------ C5. a marker that cannot be read or written holds the job


def test_a_folder_where_the_marker_belongs_holds_the_job(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    calls = fake(monkeypatch, lambda folder, n, kw: (copy_lane(kept, folder / "a1"), ok())[1])
    (paths.PRIVATE / "restored" / JOB).mkdir(parents=True)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and calls == []
    assert lines(capsys) == [collect.HOLD_MARKER.format(JOB)] * 2
    copy_lane(kept, paths.JOBS / JOB / "a1")  # a whole job by hand is still held: its marker cannot be read
    assert tick(meta) == [False] and lines(capsys) == [collect.HOLD_MARKER.format(JOB)]


def test_a_file_where_the_markers_folder_belongs_holds_the_job(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    calls = fake(monkeypatch, lambda folder, n, kw: (copy_lane(kept, folder / "a1"), ok())[1])
    paths.PRIVATE.mkdir(parents=True, exist_ok=True)
    (paths.PRIVATE / "restored").write_text("MOCK")
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and calls == [] and lines(capsys) == [collect.HOLD_MARKER.format(JOB)]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_a_marker_that_cannot_be_read_holds_the_job(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a1")
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    marker = paths.PRIVATE / "restored" / JOB
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps({"state": "stopped", "folder": collect._identity(paths.JOBS / JOB)}))
    marker.chmod(0)
    try:
        meta = new_meta(registered_prompt)
        assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted" and calls == []
    finally:
        marker.chmod(0o600)
    assert lines(capsys) == [collect.HOLD_MARKER.format(JOB)]


@pytest.mark.parametrize("which", ["restoring", "stopped", "verified"])
def test_a_marker_that_cannot_be_written_holds_the_job(monkeypatch, registered_prompt, which, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    calls = fake(monkeypatch, lambda folder, n, kw: (copy_lane(kept, folder / "a1"), stopped() if which == "stopped" else ok())[1])
    real = store.write_atomic

    def write_atomic(path, text):
        if path.parent.name == "restored" and json.loads(text)["state"] == which:
            raise PermissionError(13, "MOCK: no permission")
        return real(path, text)

    monkeypatch.setattr(store, "write_atomic", write_atomic)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"
    assert lines(capsys) == [collect.HOLD_MARKER.format(JOB)] and calls == ([] if which == "restoring" else [JOB])


def test_a_marker_that_cannot_be_written_never_stops_the_tick(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    fake(monkeypatch, lambda folder, n, kw: (copy_lane(kept, folder / "a1"), ok())[1])
    (paths.PRIVATE / "restored" / JOB).mkdir(parents=True)
    store.write_meta(new_meta(registered_prompt))
    assert collect.main() == 0 and (paths.OUTPUTS / "attempts.csv").exists()


# ----------------------------------------------- C6. the reading sheet starts a line only at a line feed

ESCAPED = {
    "\r": "\\x0d", "\x0b": "\\x0b", "\x0c": "\\x0c", "\x1c": "\\x1c", "\x1d": "\\x1d", "\x1e": "\\x1e", "\x1f": "\\x1f",
    "\x85": "\\x85", "\u2028": "\\u2028", "\u2029": "\\u2029", "\x00": "\\x00", "\x1b": "\\x1b", "\x7f": "\\x7f",
    "\x9f": "\\x9f",
}  # fmt: skip


@pytest.mark.parametrize("char", ESCAPED)
def test_every_other_control_or_separator_character_shows_written_out(char):
    assert collect._text_lines(f"a{char}b") == [f"{collect.TEXT_PREFIX}a{ESCAPED[char]}b"]


@pytest.mark.parametrize(
    "text, shown",
    [("a\nb", ["a", "b"]), ("a\r\nb", ["a", "b"]), ("a\r\r\nb", ["a\\x0d", "b"]), ("a\rb\r", ["a\\x0db\\x0d"]),
     ("a\n", ["a"]), ("a\n\n", ["a", ""]), ("", [""]), ("\n", [""]), ("a\tb", ["a\tb"]), ("\r\n\r\n", ["", ""])],
)  # fmt: skip
def test_a_text_splits_only_at_a_line_feed(text, shown):
    assert collect._text_lines(text) == [collect.TEXT_PREFIX + s for s in shown]


def test_no_character_of_a_text_starts_a_line_the_prefix_does_not_mark():
    chars = "".join(chr(c) for c in [*range(0x20), *range(0x7f, 0xa0), 0x2028, 0x2029])
    shown = collect._text_lines(f"MOCK{chars}study-0123456789ab  x1  clean{chars}")
    assert len(shown) == 3 and all(line.startswith(collect.TEXT_PREFIX) for line in shown)
    assert all(line.splitlines() == [line] for line in shown)


# --------------------------------------------------------------- C7. `cutoff replicates` takes the lock


def test_replicates_applies_the_rule_under_the_store_lock(monkeypatch):
    held = []

    def write_replicates():
        with pytest.raises(SystemExit):
            with store.lock():
                pass
        held.append(True)
        return 0

    monkeypatch.setattr(analysis, "write_replicates", write_replicates)
    assert cli.main(["replicates"]) == 0 and held == [True]


def test_replicates_waits_while_a_tick_holds_the_lock(monkeypatch):
    monkeypatch.setattr(analysis, "write_replicates", lambda: pytest.fail("the rule ran beside a tick"))
    with store.lock():
        with pytest.raises(SystemExit):
            cli.main(["replicates"])


def test_the_marker_still_records_each_verified_file(monkeypatch, registered_prompt):
    """What C4 keeps: the marker's hashes are the files' own."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    restore_rc0_over_a_folder(monkeypatch, kept)
    assert collect.show(JOB) is not None
    mark = json.loads((paths.PRIVATE / "restored" / JOB).read_text())
    assert mark["files"] == {f"a1/{n}": hashlib.sha256((kept / n).read_bytes()).hexdigest() for n in JUDGED}

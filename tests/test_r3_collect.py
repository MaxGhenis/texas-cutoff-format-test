"""Collect, round 3: an archived job counts as restored only when every file it reads is whole; a lane whose launch
record cannot be read counts as drift; a malformed record fails its attempt and the tick goes on; Subfleet's free text
stays out of the public tables; and the blinded reading files one decision at a time. Every record here is MOCK; no
test starts a command."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
from types import SimpleNamespace

import pytest
from test_bookkeeping import GRID, ROWS, archive_manifest, attempt_folder, lane_tree, mock_prompt, registered_prompt  # noqa: F401  (a fixture)
from test_dryrun import dispatch_one, lanes, pass_dry_run, write_attempt  # noqa: F401  (lanes: a fixture)
from test_dryrun import lane_folder as write_lane
from test_response import answer, fenced

from cutoff import audit, cli, collect, dispatch, dryrun, paths, store

JOB = "20261114-123739-tcf-mock-a1"
JUDGED = ("launch.json", "finalization.json", "prompt.sent.md", "stream.jsonl")
DEEP = 100_000
READER = f"{audit.CLAUDE_MODEL}, Subfleet job 20261207-120000-tcf-reader"
TEXT = "MOCK: the provider's system prompt says the Republican keeps the governorship."
LATER = next(r for r in ROWS if r["family"] == "opus" and r["arm"] == "grid" and r["order"] > GRID["order"])


# ----------------------------------------------------------------------------------------------- helpers


def setup_archive(lanes_, job=JOB, tree=None):
    """Archive rows for `job` with the lanes [(attempt_id, state)], and a complete answering lane's files kept aside.
    The archive's manifest lists `tree` (`archive_manifest`), by default every kept file in each lane folder the rows
    name."""
    rows = {"jobs": [{"job_id": job, "state": "succeeded", "finished_at": "2026-11-14T20:03:34Z"}],
            "attempts": [{"job_id": job, "attempt_id": aid, "state": st, "lane_id": "MOCK"} for aid, st in lanes_]}  # fmt: skip
    (paths.JOBS.parent / "archive" / job).mkdir(parents=True)
    (paths.JOBS.parent / "archive" / job / "rows.json").write_text(json.dumps({"job_id": job, "rows": rows}))
    kept = paths.PRIVATE / "MOCK-archived-attempt"
    if not kept.exists():
        shutil.copytree(attempt_folder(fenced(answer())), kept)
        shutil.rmtree(store.contexts_dir() / GRID["context"])
    named = [aid.rpartition("/")[2] for aid, _ in lanes_ if collect.lane_folder(job, aid) is not None]
    archive_manifest(job, lane_tree(kept, *named) if tree is None else tree)
    return kept


class Writes:
    """Every path the package writes while armed (the fake Subfleet disarms it)."""

    def __init__(self, monkeypatch):
        self.paths, self.armed = [], True
        for name in ("write_text", "write_bytes", "mkdir", "touch"):
            orig = getattr(pathlib.Path, name)

            def wrap(p, *a, _orig=orig, **k):
                if self.armed:
                    self.paths.append(p)
                return _orig(p, *a, **k)

            monkeypatch.setattr(pathlib.Path, name, wrap)
        orig_copy = shutil.copyfile

        def copyfile(src, dst, *a, **k):
            if self.armed:
                self.paths.append(pathlib.Path(dst))
            return orig_copy(src, dst, *a, **k)

        monkeypatch.setattr(shutil, "copyfile", copyfile)

    def outside(self):
        root = paths.PRIVATE.resolve()
        return [p for p in self.paths if not pathlib.Path(p).resolve().is_relative_to(root)]


def fake(monkeypatch, restore, writes=None):
    """A Subfleet that no longer shows the job and whose restore never writes over a folder that is there."""
    calls = []

    def run(cmd, **kwargs):
        if cmd[:3] == ["subfleet", "runs", "show"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="MOCK: unknown job")
        assert cmd[:3] == ["subfleet", "retention", "restore"]
        calls.append(cmd[3])
        folder = paths.JOBS / cmd[3]
        if folder.exists():
            return SimpleNamespace(returncode=1, stdout="", stderr="MOCK: exists")
        if writes:
            writes.armed = False
        try:
            return restore(folder, len(calls), kwargs)
        finally:
            if writes:
                writes.armed = True

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def ok():
    return SimpleNamespace(returncode=0, stdout="{}", stderr="")


def stopped():
    return SimpleNamespace(returncode=1, stdout="", stderr="MOCK: stopped")


def new_meta(digest, job=JOB, row=GRID):
    return {"context": row["context"], "attempts": [{"attempt": 1, "job_id": job, "prompt_sha256": digest, "state": "submitted"}]}


def copy_lane(kept, dest, skip=(), truncate=None, launch=None):
    dest.mkdir(parents=True, exist_ok=True)
    for f in kept.iterdir():
        if f.name in skip:
            continue
        data = json.dumps(launch).encode() if launch is not None and f.name == "launch.json" else f.read_bytes()
        if f.name == truncate:
            data = data[: len(data) // 2]
        (dest / f.name).write_bytes(data)


def tick(meta, n=1):
    return [collect.collect_attempt(GRID, meta, meta["attempts"][0]) for _ in range(n)]


def verified(job=JOB) -> bool:
    try:
        return json.loads((paths.PRIVATE / "restored" / job).read_text()).get("state") == "verified"
    except (OSError, ValueError):
        return False


# ------------------------------------------------------------------------ 1. an archived job comes back whole


def test_a_restore_that_stops_after_making_the_folder_holds_until_a_restore_finishes(monkeypatch, registered_prompt, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    writes = Writes(monkeypatch)

    def restore(folder, n, kw):
        if n == 1:
            (folder / "a1").mkdir(parents=True)
            return stopped()
        copy_lane(kept, folder / "a1")
        return ok()

    calls = fake(monkeypatch, restore, writes)
    meta = new_meta(registered_prompt)
    assert tick(meta, 3) == [False, False, False] and meta["attempts"][0]["state"] == "submitted"
    assert capsys.readouterr().out.count(f"holding {JOB}") == 3
    shutil.rmtree(paths.JOBS / JOB)  # a person clears the folder the stopped restore left
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed", meta["attempts"][0].get("problems")
    assert calls == [JOB] * 2 and verified() and writes.outside() == []  # no restore over the folder a stopped one left


@pytest.mark.parametrize("missing", JUDGED)
def test_a_restore_that_exits_0_with_a_judged_file_missing_holds(monkeypatch, registered_prompt, missing, capsys):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", skip=(missing,) if n == 1 else ())
        return ok()

    fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert f"holding {JOB}" in capsys.readouterr().out and not verified()
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed"


def test_a_restore_that_exits_0_with_only_the_job_folder_holds(monkeypatch, registered_prompt):
    setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        folder.mkdir(parents=True)
        return ok()

    fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"


@pytest.mark.parametrize("lane_rows", [[(f"{JOB}/a1", "succeeded")], []])
def test_a_restore_that_exits_0_and_leaves_no_job_folder_holds(monkeypatch, registered_prompt, lane_rows, capsys):
    """With no lane rows at all, the job's folder is the only sign the restore put anything back."""
    setup_archive(lane_rows)
    fake(monkeypatch, lambda folder, n, kw: ok())
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert capsys.readouterr().out.count(f"holding {JOB}") == 2


def test_a_finished_restore_whose_file_is_later_removed_holds(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        return ok()

    fake(monkeypatch, restore)
    assert collect.show(JOB) is not None and verified()
    (paths.JOBS / JOB / "a1" / "stream.jsonl").unlink()  # a later prune takes a file; the folder stays
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_a_finished_restore_whose_file_later_changes_holds(monkeypatch, registered_prompt):
    """The marker records what the finished restore verified, and each later check reads it again."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        return ok()

    fake(monkeypatch, restore)
    assert collect.show(JOB) is not None and verified()
    sent = paths.JOBS / JOB / "a1" / "prompt.sent.md"
    sent.write_bytes(sent.read_bytes()[:10])  # still a file with text, but not the one the restore verified
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_an_earlier_restores_marker_never_vouches_for_a_later_one(monkeypatch, registered_prompt):
    """A restore finishes, the tick stops before the attempt is saved, retention archives the job again, and the next
    restore stops partway."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        if n == 1:
            copy_lane(kept, folder / "a1")
            return ok()
        copy_lane(kept, folder / "a1", truncate="prompt.sent.md")
        return stopped()

    calls = fake(monkeypatch, restore)
    assert collect.show(JOB) is not None and verified()
    shutil.rmtree(paths.JOBS / JOB)  # retention archives the job again
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert calls == [JOB] * 2 and not verified()


def test_a_job_with_no_answer_whose_restore_stops_holds_then_is_lost(monkeypatch, registered_prompt):
    """Fix run 8: the lane has no start time and its folder no launch record, so it never started (records-b, B3
    widened); Subfleet did not cancel the job, so it is `lost` (records-c), as this test had it before records-b."""
    setup_archive([(f"{JOB}/a1", "failed")], tree={"a1": None})  # the lane failed before it launched: an empty folder

    def restore(folder, n, kw):
        (folder / "a1").mkdir(parents=True)
        return stopped() if n == 1 else ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "lost"
    assert calls == [JOB] * 2


@pytest.mark.parametrize("lane_state, state", [("failed", "lost"), ("succeeded", "passed")])
def test_a_complete_restore_by_hand_counts_without_another_restore(monkeypatch, registered_prompt, lane_state, state):
    kept = setup_archive([(f"{JOB}/a1", lane_state)])
    copy_lane(kept, paths.JOBS / JOB / "a1")  # a person's own restore, with nothing missing or cut short
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore over a complete folder"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == state and calls == []


@pytest.mark.parametrize("cut", ["launch.json", "finalization.json", "stream.jsonl"])
@pytest.mark.parametrize("lane_state", ["succeeded", "failed"])
def test_a_restore_by_hand_with_a_record_cut_short_holds(monkeypatch, registered_prompt, cut, lane_state, capsys):
    """Each lane that launched shows its launch record whole, and an answering lane every file `judge` reads."""
    if lane_state == "failed" and cut != "launch.json":
        pytest.skip("a lane with no answer has only its launch record read")
    kept = setup_archive([(f"{JOB}/a1", lane_state)])
    copy_lane(kept, paths.JOBS / JOB / "a1", truncate=cut)
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert capsys.readouterr().out.count(f"holding {JOB}") == 2


@pytest.mark.parametrize("states", [("failed", "succeeded"), ("succeeded", "failed"), ("succeeded", "succeeded")])
@pytest.mark.parametrize("cut_lane", ["a1", "a2"])
def test_every_lane_counts_not_just_one(monkeypatch, registered_prompt, states, cut_lane):
    """Two lanes launched, in either order; one has its launch record cut short and the other is whole."""
    kept = setup_archive([(f"{JOB}/a1", states[0]), (f"{JOB}/a2", states[1])])
    for name in ("a1", "a2"):
        copy_lane(kept, paths.JOBS / JOB / name, truncate="launch.json" if name == cut_lane else None)
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_a_stream_whose_last_line_is_cut_holds(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a1")
    (paths.JOBS / JOB / "a1" / "stream.jsonl").write_bytes((kept / "stream.jsonl").read_bytes() + b'{"type": "res')
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False]


def test_a_restore_the_timeout_ends_before_any_file_holds(monkeypatch, registered_prompt, capsys):
    setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        (folder / "a1").mkdir(parents=True)
        raise subprocess.TimeoutExpired(["subfleet"], kw.get("timeout"))

    fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert capsys.readouterr().out.count(f"holding {JOB}") == 2 and not verified()


@pytest.mark.parametrize("cut", JUDGED)
def test_a_restore_the_timeout_ends_while_it_copies_a_file_holds(monkeypatch, registered_prompt, cut):
    """Every judged file is there and one is cut short. Even a cut prompt, which no parse can show, holds: this
    package's own restore stopped, so nothing in that folder counts until a restore finishes."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        if n == 1:
            copy_lane(kept, folder / "a1", truncate=cut)
            raise subprocess.TimeoutExpired(["subfleet"], kw.get("timeout"))
        copy_lane(kept, folder / "a1")
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB] * 2


def test_a_restore_that_stops_between_two_lanes_holds_and_then_counts_both(monkeypatch, registered_prompt):
    """Lane a1 started in another shape and gave no answer; lane a2 answered. The first restore stops after a2."""
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")])
    drifted = json.loads((kept / "launch.json").read_text())
    drifted["argv"] = [*drifted["argv"], "--MOCK-other-flag"]
    archive_manifest(JOB, {**lane_tree(kept, "a1", launch=json.dumps(drifted).encode()), **lane_tree(kept, "a2")})

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a2")
        if n == 1:
            return stopped()
        copy_lane(kept, folder / "a1", launch=drifted)
        return ok()

    fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True]
    att = meta["attempts"][0]
    full = {audit.launch_shape(json.loads((kept / "launch.json").read_text())), audit.launch_shape(drifted)}
    assert att["state"] == "passed" and set(att["lane_launch_shapes"]) == full


def test_a_tick_that_dies_during_a_restore_leaves_nothing_that_counts(monkeypatch, registered_prompt, capsys):
    """The tick is killed while Subfleet restores, so the restore's end is never on record. Every file collect reads
    is there and parses, with the prompt cut short: nothing in that folder counts until a restore finishes."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        if n == 1:
            copy_lane(kept, folder / "a1", truncate="prompt.sent.md")
            raise KeyboardInterrupt  # the tick dies here
        copy_lane(kept, folder / "a1")
        return ok()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    with pytest.raises(KeyboardInterrupt):
        tick(meta)
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted"
    assert capsys.readouterr().out.count(f"holding {JOB}") == 2
    shutil.rmtree(paths.JOBS / JOB)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB] * 3


def stop_with_a_cut_prompt(monkeypatch, registered_prompt):
    """One tick whose restore copies every file, the prompt cut short, and stops. Returns the whole files, the
    restore calls and the attempt's meta."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", truncate="prompt.sent.md")
        return stopped()

    calls = fake(monkeypatch, restore)
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False]
    return kept, calls, meta


def test_after_a_stopped_restore_a_complete_restore_by_hand_counts(monkeypatch, registered_prompt):
    """The marker names the folder the stopped restore left, so another folder in its place is judged by its files."""
    kept, calls, meta = stop_with_a_cut_prompt(monkeypatch, registered_prompt)
    (paths.JOBS / JOB).rename(paths.JOBS / "MOCK-set-aside")  # a person takes the stopped restore's folder away ...
    copy_lane(kept, paths.JOBS / JOB / "a1")  # ... and puts the job back whole
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == [JOB]


def test_the_folder_a_stopped_restore_left_never_counts_even_once_its_files_look_whole(monkeypatch, registered_prompt):
    kept, calls, meta = stop_with_a_cut_prompt(monkeypatch, registered_prompt)
    copy_lane(kept, paths.JOBS / JOB / "a1")  # written over in place: the same folder, every file now whole
    assert tick(meta, 2) == [False, False] and meta["attempts"][0]["state"] == "submitted" and calls == [JOB]


@pytest.mark.parametrize(
    "name, data",
    [("prompt.sent.md", b""), ("stream.jsonl", b""), ("stream.jsonl", b"\n \n"), ("stream.jsonl", b"[1]\n"),
     ("launch.json", b"[1]"), ("launch.json", b""), ("finalization.json", b'"MOCK"'), ("finalization.json", b"7")],
)  # fmt: skip
def test_a_restore_by_hand_with_an_empty_file_or_json_of_another_type_holds(monkeypatch, registered_prompt, name, data):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a1")
    (paths.JOBS / JOB / "a1" / name).write_bytes(data)
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_a_lane_that_kept_its_stream_as_stdout_counts(monkeypatch, registered_prompt):
    """Subfleet keeps a Codex lane's events in `stdout`; collect reads that file when there is no `stream.jsonl`."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    archive_manifest(JOB, {k.replace("stream.jsonl", "stdout"): v for k, v in lane_tree(kept, "a1").items()})
    copy_lane(kept, paths.JOBS / JOB / "a1")
    (paths.JOBS / JOB / "a1" / "stream.jsonl").rename(paths.JOBS / JOB / "a1" / "stdout")
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True] and meta["attempts"][0]["state"] == "passed" and calls == []


@pytest.mark.parametrize("marker", ["2026-11-14T20:03:34Z\n", "[1]\n", ""])
@pytest.mark.parametrize("whole", [True, False])
def test_a_marker_that_names_no_file_vouches_for_nothing(monkeypatch, registered_prompt, marker, whole):
    """Before markers named files, a finished restore left a bare time, and that marker stood in for the files."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a1", skip=() if whole else ("finalization.json",))
    (paths.PRIVATE / "restored").mkdir(parents=True)
    (paths.PRIVATE / "restored" / JOB).write_text(marker)
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [whole] and meta["attempts"][0]["state"] == ("passed" if whole else "submitted")


def test_a_verified_marker_with_no_record_of_its_files_holds(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    copy_lane(kept, paths.JOBS / JOB / "a1")
    (paths.PRIVATE / "restored").mkdir(parents=True)
    (paths.PRIVATE / "restored" / JOB).write_text(json.dumps({"state": "verified"}))
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_the_marker_records_each_verified_file_and_a_later_check_reads_them_again(monkeypatch, registered_prompt):
    kept = setup_archive([(f"{JOB}/a1", "failed"), (f"{JOB}/a2", "succeeded")])
    archive_manifest(JOB, {"a1/launch.json": (kept / "launch.json").read_bytes(), **lane_tree(kept, "a2")})

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", skip=("finalization.json", "prompt.sent.md", "stream.jsonl"))
        copy_lane(kept, folder / "a2")
        return ok()

    calls = fake(monkeypatch, restore)
    rows = collect.show(JOB)
    mark = json.loads((paths.PRIVATE / "restored" / JOB).read_text())
    digest = lambda name: hashlib.sha256((kept / name).read_bytes()).hexdigest()  # noqa: E731
    assert mark["state"] == "verified" and mark["files"] == {
        "a1/launch.json": digest("launch.json"), **{f"a2/{name}": digest(name) for name in JUDGED}}
    assert collect.show(JOB) == rows and calls == [JOB]  # every file still hashes as verified: no second restore
    (paths.JOBS / JOB / "a1" / "launch.json").unlink()  # the lane that gave no answer loses its launch record
    assert collect.show(JOB) is None and calls == [JOB]  # no restore over the verified folder: a person clears it


def test_a_show_that_times_out_leaves_the_attempt_and_the_tick_goes_on(monkeypatch, registered_prompt):
    def run(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))

    monkeypatch.setattr(subprocess, "run", run)
    store.write_meta(new_meta(registered_prompt))
    assert collect.show(JOB) is None
    assert collect.main() == 0 and store.read_meta(GRID["context"])["attempts"][0]["state"] == "submitted"


@pytest.mark.parametrize("field, row", [("attempts", "MOCK"), ("attempts", 7), ("attempts", [1]), ("jobs", ["MOCK"]),
                                        ("jobs", "MOCK")])  # fmt: skip
def test_an_archived_row_of_another_json_type_fails_its_attempt(monkeypatch, registered_prompt, field, row):
    """As for a row `runs show` gives: the attempt fails with the fixed problem instead of waiting for ever."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])
    path = paths.JOBS.parent / "archive" / JOB / "rows.json"
    data = json.loads(path.read_text())
    data["rows"][field].insert(0, row)
    path.write_text(json.dumps(data))
    copy_lane(kept, paths.JOBS / JOB / "a1")
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("the folder is there"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    assert meta["attempts"][0]["state"] == "failed" and meta["attempts"][0]["problems"] == [collect.MALFORMED]


@pytest.mark.parametrize("rows", ["MOCK", ["MOCK"], {"jobs": []}, {"attempts": []}, {"jobs": 7, "attempts": []}, None])
def test_an_archive_whose_rows_do_not_read_is_no_archive(monkeypatch, registered_prompt, rows):
    setup_archive([(f"{JOB}/a1", "succeeded")])
    (paths.JOBS.parent / "archive" / JOB / "rows.json").write_text(json.dumps({"job_id": JOB, "rows": rows}))
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore"))
    meta = new_meta(registered_prompt)
    assert tick(meta) == [False] and meta["attempts"][0]["state"] == "submitted"


def test_a_timeout_never_stops_the_tick(monkeypatch, registered_prompt):
    """Through `collect.main`: a restore the timeout cuts short holds its attempt, and the tables still get written."""
    kept = setup_archive([(f"{JOB}/a1", "succeeded")])

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1", truncate="launch.json")
        raise subprocess.TimeoutExpired(["subfleet"], kw.get("timeout"))

    fake(monkeypatch, restore)
    store.write_meta(new_meta(registered_prompt))
    for _ in range(3):
        assert collect.main() == 0 and (paths.OUTPUTS / "attempts.csv").exists()
        (paths.OUTPUTS / "attempts.csv").unlink()
    assert store.read_meta(GRID["context"])["attempts"][0]["state"] == "submitted"


BAD_IDS = ["../outside/a1", "/MOCK-absolute/a1", f"{JOB}/../{JOB}/a1", f"{JOB}/a1/../../x", "", f"{JOB}/a1\n",
           f"{JOB}/a0", f"{JOB}/b1", f"{JOB}/a١", "20261114-000000-other/a1", f"{JOB}/../20261114-000000-other/a1"]  # fmt: skip


@pytest.mark.parametrize("aid", BAD_IDS)
def test_an_attempt_id_that_is_not_this_jobs_builds_no_path(aid):
    paths.JOBS.mkdir(parents=True, exist_ok=True)  # so `..` and `.` under it name folders that are there
    assert collect.lane_folder(JOB, aid) is None
    assert collect.lane_folder(JOB, f"{JOB}/a1") == paths.JOBS / JOB / "a1"
    for job in ("../x", "..", ".", "a/b", "", "MOCK job", None, 7):
        assert collect.lane_folder(job, f"{job}/a1") is None
        assert not collect.restored(job, [])


@pytest.mark.parametrize("job", [f"../archive/{JOB}", f"{JOB}/../{JOB}", f"./{JOB}", f"{JOB}/", f"{JOB}\n", f"x{JOB}",
                                 JOB.replace("2026", "\u0662\u0660\u0662\u0666")])  # fmt: skip
def test_a_job_id_not_in_subfleets_form_reads_no_archive_and_starts_no_restore(monkeypatch, registered_prompt, job):
    """Each id here reaches the archive's rows if joined to a path; none is a job id as Subfleet makes one."""
    setup_archive([(f"{JOB}/a1", "succeeded")])
    writes = Writes(monkeypatch)
    calls = fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore"), writes)
    assert collect.archived(job) is None and collect.show(job) is None
    assert calls == [] and writes.paths == [] and not (paths.PRIVATE / "restored").exists()


@pytest.mark.parametrize("state", ["running", "queued", None, "MOCK sentinel", ""])
def test_a_job_that_has_not_ended_leaves_its_attempt_untouched(monkeypatch, registered_prompt, state):
    meta = new_meta(registered_prompt)
    before = json.loads(json.dumps(meta))
    monkeypatch.setattr(collect, "show", lambda job_id: {"job": {"state": state, "finished_at": "MOCK"}, "attempts": []})
    assert tick(meta) == [False] and meta == before


@pytest.mark.parametrize("aid", BAD_IDS)
@pytest.mark.parametrize("finishes", [False, True])
def test_an_attempt_id_with_path_characters_never_reads_or_writes_outside(monkeypatch, registered_prompt, aid, finishes):
    kept = setup_archive([(aid, "succeeded")])
    other = paths.JOBS / "20261114-000000-other" / "a1"
    copy_lane(kept, other)  # another job's complete folder, which an id could climb into
    writes = Writes(monkeypatch)

    def restore(folder, n, kw):
        copy_lane(kept, folder / "a1")
        return ok() if finishes else stopped()

    fake(monkeypatch, restore, writes)
    meta = new_meta(registered_prompt)
    tick(meta, 2)
    att = meta["attempts"][0]
    assert writes.outside() == []
    if finishes:  # Subfleet's rows name a lane outside the job: a malformed record
        assert att["state"] == "failed" and att["problems"] == [collect.MALFORMED]
    else:
        assert att["state"] == "submitted"


# ----------------------------------------------------------------- 2. every lane that started shows its launch


UNREADABLE_LAUNCHES = {
    "cut short": lambda p: p.write_bytes(p.read_bytes()[:40]),
    "argv renamed": lambda p: p.write_text(json.dumps({"args": json.loads(p.read_text())["argv"]})),
    "argv empty": lambda p: p.write_text(json.dumps({**json.loads(p.read_text()), "argv": []})),
    "argv not a list": lambda p: p.write_text(json.dumps({**json.loads(p.read_text()), "argv": "MOCK"})),
    "a folder": lambda p: (p.unlink(), p.mkdir()),
    "not UTF-8": lambda p: p.write_bytes(b"\xff" + p.read_bytes()),
    "unreadable to the user": lambda p: p.chmod(0),
    "a list": lambda p: p.write_text("[1, 2]"),
    "nested past the parser": lambda p: p.write_bytes(b"[" * DEEP + b"]" * DEEP),
}


@pytest.mark.parametrize("variant", UNREADABLE_LAUNCHES)
def test_a_lane_whose_launch_record_cannot_be_read_counts_as_another_shape(lanes, monkeypatch, variant):  # noqa: F811
    """A lane that started and gave no answer, and whose launch.json exists but yields no shape, fails closed:
    `lane_launches` gives it `collect.UNREADABLE`, a shape no dry run tried, so the dry run is left behind."""
    if variant == "unreadable to the user" and os.geteuid() == 0:
        pytest.skip("root reads a file of any mode")
    fam = "opus"
    own = pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    folder = paths.JOBS / att["job_id"] / "a1"
    write_lane(fam, folder, launch_changed=False)
    UNREADABLE_LAUNCHES[variant](folder / "launch.json")
    info = {"job": {"state": "failed", "finished_at": "2026-11-20T11:30:00Z"},
            "attempts": [{"state": "failed", "attempt_id": f"{att['job_id']}/a1"}]}  # fmt: skip
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    assert collect.main() == 0
    att = store.read_meta(row["context"])["attempts"][0]
    assert att["state"] == "lost" and att["lane_launch_shapes"] == [collect.UNREADABLE]
    assert collect.UNREADABLE != own and dryrun.standing(fam) == "due"
    copy = store.contexts_dir() / row["context"] / "a1" / "launch.lane1.json"  # kept for a person to read
    if variant in ("a folder", "unreadable to the user"):
        assert not copy.exists()
    else:
        assert copy.read_bytes() == (folder / "launch.json").read_bytes()


def test_a_lane_with_no_launch_record_still_counts_for_nothing(lanes, monkeypatch):  # noqa: F811
    fam = "opus"
    pass_dry_run(fam, "2026-11-20T10:00:00Z")
    row, att = dispatch_one(fam, monkeypatch, "2026-11-20T11:00:00Z")
    folder = paths.JOBS / att["job_id"] / "a1"
    write_lane(fam, folder, launch_changed=False)
    (folder / "launch.json").unlink()
    info = {"job": {"state": "failed"}, "attempts": [{"state": "failed", "attempt_id": f"{att['job_id']}/a1"}]}
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    assert collect.main() == 0
    assert store.read_meta(row["context"])["attempts"][0]["lane_launch_shapes"] == []
    assert dryrun.standing(fam) == "passed"


def test_the_unreadable_shape_can_never_equal_a_launch_shape():
    assert collect.UNREADABLE == "unreadable" and not re.fullmatch(r"[0-9a-f]{64}", collect.UNREADABLE)
    # fix run 8, records-b (B3 widened): the row with no lane id claims a start by its start time; without one it
    # never started and adds nothing (tests/test_r8b_recordsb.py)
    info = {"attempts": [{"state": "failed", "attempt_id": "../x/a1"}, "MOCK", {"state": "failed", "started_at": "2026-11-20T11:00:00Z"}]}
    assert collect.lane_launches(info, paths.PRIVATE / "MOCK-lanes", JOB) == [collect.UNREADABLE] * 3
    for lanes_ in ("MOCK", {"a1": {}}, 7):  # lane rows of the wrong type show no launch at all: another shape
        assert collect.lane_launches({"attempts": lanes_}, paths.PRIVATE / "MOCK-lanes", JOB) == [collect.UNREADABLE]
    for none in ({"attempts": None}, {"attempts": []}, {}, "MOCK", None):  # no lane started
        assert collect.lane_launches(none, paths.PRIVATE / "MOCK-lanes", JOB) == []
    assert not (paths.PRIVATE / "MOCK-lanes").exists()


@pytest.mark.parametrize("error", [TypeError, ValueError, RecursionError])
def test_a_launch_the_audit_cannot_hash_gives_no_shape(monkeypatch, error):
    def too_deep(launch):
        raise error("MOCK")

    monkeypatch.setattr(audit, "launch_shape", too_deep)
    assert collect._shape({"argv": ["MOCK"]}) is None
    (paths.JOBS / JOB / "a1").mkdir(parents=True)
    (paths.JOBS / JOB / "a1" / "launch.json").write_text(json.dumps({"argv": ["MOCK"]}))
    info = {"attempts": [{"state": "failed", "attempt_id": f"{JOB}/a1"}]}
    assert collect.lane_launches(info, paths.PRIVATE / "MOCK-lanes", JOB) == [collect.UNREADABLE]


@pytest.mark.parametrize("aid", [None, 7, "", "../outside/a1", f"{JOB}/../{JOB}/a1", "20261114-000000-other/a1"])
@pytest.mark.parametrize("answered", [False, True])
def test_a_lane_with_no_answer_whose_row_names_no_lane_counts_as_another_shape(monkeypatch, registered_prompt, aid, answered):
    """Its launch record cannot be looked for, so it fails closed. The attempt stands by its other lanes: lost when
    none answered, and judged on the lane that did."""
    kept = setup_archive([])  # only for the whole lane's files
    other = paths.JOBS / "20261114-000000-other" / "a1"
    copy_lane(kept, other)  # another job's lane, which an id could climb into
    # fix run 8, records-b (B3 widened): a row with no lane id claims a start by its start time; with neither, it
    # never started (tests/test_r8b_recordsb.py)
    rows = [{"state": "failed", "started_at": "2026-11-20T11:00:00Z"} if aid is None else {"state": "failed", "attempt_id": aid}]
    if answered:
        copy_lane(kept, paths.JOBS / JOB / "a2")
        rows.append({"state": "succeeded", "attempt_id": f"{JOB}/a2"})
    monkeypatch.setattr(collect, "show", lambda job_id: {"job": {"state": "succeeded" if answered else "failed"}, "attempts": rows})
    meta = new_meta(registered_prompt)
    assert tick(meta) == [True]
    att = meta["attempts"][0]
    if aid == 7:  # fix run 8 (B4): a lane id that is neither text nor null is a malformed row
        assert att["state"] == "failed" and att["problems"] == [collect.MALFORMED]
    else:
        assert att["state"] == ("passed" if answered else "lost"), att.get("problems")
    own = audit.launch_shape(json.loads((kept / "launch.json").read_text()))
    assert att["lane_launch_shapes"] == ([collect.UNREADABLE, own] if answered else [collect.UNREADABLE])
    assert not list((store.contexts_dir() / GRID["context"]).rglob("launch.lane1.json"))  # nothing copied for that lane


# --------------------------------------------------------- 3. a malformed record fails its attempt; the tick goes on


JOB_BAD, JOB_GOOD = "20261207-120000-tcf-bad", "20261207-120000-tcf-good"


@pytest.fixture
def prompts(monkeypatch):
    hashes = {r["prompt"]: hashlib.sha256(mock_prompt(r["prompt"]).encode()).hexdigest() for r in ROWS}
    monkeypatch.setattr(dispatch, "prompt_hashes", lambda: hashes)
    return hashes


def lane(job, row):
    """A complete answering lane under Subfleet's jobs, and the show record that names it."""
    folder = attempt_folder(fenced(answer()), row)
    src = paths.JOBS / job / "a1"
    src.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(folder), str(src))
    shutil.rmtree(store.contexts_dir() / row["context"])
    return src, {"job": {"state": "succeeded", "finished_at": "2026-12-07T12:00:00Z"},
                 "attempts": [{"state": "succeeded", "attempt_id": f"{job}/a1", "lane_id": "MOCK"}]}  # fmt: skip


def rewrite(name, data):
    return lambda folder: (folder / name).write_bytes(data(folder / name) if callable(data) else data)


def final_with_a_lone_surrogate(folder):
    lines = []
    for ln in (folder / "stream.jsonl").read_text().splitlines():
        e = json.loads(ln)
        if e.get("type") == "result":
            e["result"] += "\ud800"
        lines.append(json.dumps(e))
    (folder / "stream.jsonl").write_text("\n".join(lines) + "\n")


INFO_CASES = {
    "show gives a list": lambda i: [i],
    "show gives a string": lambda i: "MOCK",
    "the job is a list": lambda i: {**i, "job": [i["job"]]},
    "the job's state is a list": lambda i: {**i, "job": {**i["job"], "state": ["succeeded"]}},
    "the lanes are a dict": lambda i: {**i, "attempts": {"a1": i["attempts"][0]}},
    "the lanes are a string": lambda i: {**i, "attempts": "MOCK"},
    "a lane row is a string": lambda i: {**i, "attempts": [json.dumps(i["attempts"][0])]},
    "a lane's id is a number": lambda i: {**i, "attempts": [{**i["attempts"][0], "attempt_id": 1}]},
    "a lane has no id": lambda i: {**i, "attempts": [{"state": "succeeded", "lane_id": "MOCK"}]},
    "a lane's id names another job": lambda i: {**i, "attempts": [{**i["attempts"][0], "attempt_id": f"{JOB_GOOD}/a1"}]},
    "a lane's id climbs": lambda i: {**i, "attempts": [{**i["attempts"][0], "attempt_id": f"{JOB_BAD}/../{JOB_GOOD}/a1"}]},
}
FILE_CASES = {
    "launch.json empty": (rewrite("launch.json", b""), "launch.json"),
    "launch.json cut short": (rewrite("launch.json", lambda p: p.read_bytes()[:40]), "launch.json"),
    "launch.json a list": (rewrite("launch.json", b"[1, 2]"), "launch.json"),
    "launch.json not UTF-8": (rewrite("launch.json", lambda p: p.read_bytes() + b"\xff"), "launch.json"),
    "launch.json nested past the parser": (rewrite("launch.json", b"[" * DEEP + b"]" * DEEP), "launch.json"),
    "finalization.json empty": (rewrite("finalization.json", b""), "finalization.json"),
    "finalization.json cut short": (rewrite("finalization.json", lambda p: p.read_bytes()[:20]),
                                    "finalization.json"),
    "finalization.json a list": (rewrite("finalization.json", b"[1]"), "finalization.json"),
    "finalization.json a string": (rewrite("finalization.json", b'"MOCK"'), "finalization.json"),
    "finalization.json not UTF-8": (rewrite("finalization.json", lambda p: b"\xff" + p.read_bytes()),
                                    "finalization.json"),
    "finalization.json nested past the parser": (rewrite("finalization.json", b"[" * DEEP + b"]" * DEEP),
                                                 "finalization.json"),
    "the stream not UTF-8": (rewrite("stream.jsonl", lambda p: p.read_bytes() + b"\xff\xfe\n"), "stream"),
    "the stream ends in a cut character": (rewrite("stream.jsonl", lambda p: p.read_bytes() + '{"t": "é'.encode()[:-1]),
                                           "stream"),
    "the result holds a lone surrogate": (final_with_a_lone_surrogate, None),
    "launch.json unreadable to the user": (lambda folder: (folder / "launch.json").chmod(0), None),
}  # fmt: skip


def two_contexts(monkeypatch, prompts, bad_info):
    """GRID's attempt has a malformed record and LATER's, further down the order, is clean."""
    good_src, good = lane(JOB_GOOD, LATER)
    bad_src, info = lane(JOB_BAD, GRID)
    shows = {JOB_GOOD: good, JOB_BAD: bad_info(info)}
    monkeypatch.setattr(collect, "show", lambda job_id: shows[job_id])
    for job, row in ((JOB_BAD, GRID), (JOB_GOOD, LATER)):
        store.write_meta(new_meta(prompts[row["prompt"]], job, row))
    return bad_src


def collected(row):
    return store.read_meta(row["context"])["attempts"][0]


@pytest.mark.parametrize("case", INFO_CASES)
def test_a_malformed_subfleet_record_fails_its_attempt_and_the_tick_goes_on(monkeypatch, prompts, case):
    two_contexts(monkeypatch, prompts, INFO_CASES[case])
    assert collect.main() == 0
    bad = collected(GRID)
    assert bad["state"] == "failed" and bad["problems"] == [collect.MALFORMED]
    if case.startswith(("the lanes", "a lane")):  # lane rows that show no launch count as another launch shape
        assert bad["lane_launch_shapes"] == [collect.UNREADABLE]
    else:
        assert "lane_launch_shapes" not in bad
    assert collected(LATER)["state"] == "passed"
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        assert {r["context"]: r["state"] for r in csv.DictReader(f)} == {GRID["context"]: "failed", LATER["context"]: "passed"}


@pytest.mark.parametrize("case", FILE_CASES)
def test_a_record_that_does_not_read_fails_its_attempt_and_the_tick_goes_on(monkeypatch, prompts, case):
    if case.endswith("unreadable to the user") and os.geteuid() == 0:
        pytest.skip("root reads a file of any mode")
    mutate, record = FILE_CASES[case]
    problem = collect.NOT_UTF8 if record == "stream" else collect.RECORD_PROBLEM.format(record) if record else None
    mutate(two_contexts(monkeypatch, prompts, lambda i: i))
    assert collect.main() == 0
    bad = collected(GRID)
    assert bad["state"] != "submitted"
    if problem:  # the record's own fixed problem, and the audit then read what it was given
        assert bad["state"] == "failed" and problem in bad["problems"] and collect.AUDIT_PROBLEM not in bad["problems"]
    assert collected(LATER)["state"] == "passed"


def test_a_folder_in_place_of_a_kept_record_reads_as_no_object():
    folder = paths.PRIVATE / "MOCK-records"
    (folder / "launch.json").mkdir(parents=True)
    problems: list[str] = []
    assert collect._record(folder / "launch.json", problems) is None
    assert problems == [collect.RECORD_PROBLEM.format("launch.json")]
    assert collect._record(folder / "finalization.json", problems) is None and len(problems) == 1  # no such file


@pytest.mark.parametrize("error", [AttributeError, TypeError, ValueError, KeyError, IndexError, RecursionError])
def test_a_record_the_audit_cannot_read_fails_its_attempt_and_the_tick_goes_on(monkeypatch, prompts, error):
    """Whatever the audit raises on a record's inner shape, `judge` fails that attempt with a fixed problem."""
    bad_src = two_contexts(monkeypatch, prompts, lambda i: i)
    launch = json.loads((bad_src / "launch.json").read_text())
    (bad_src / "launch.json").write_text(json.dumps({**launch, "MOCK-bad-record": True}))
    real = audit.claude

    def claude(stream, launch, finalization, sandbox):
        if "MOCK-bad-record" in launch:
            raise error("MOCK: QQ99auditSENT")
        return real(stream, launch, finalization, sandbox)

    monkeypatch.setattr(audit, "claude", claude)
    assert collect.main() == 0
    bad = collected(GRID)
    assert bad["state"] == "failed" and bad["problems"][0] == collect.AUDIT_PROBLEM
    assert bad["model_served"] is None and bad["attested"] is False and bad["launch_shape"]
    assert collected(LATER)["state"] == "passed"
    assert "QQ99auditSENT" not in (paths.OUTPUTS / "attempts.csv").read_text()


def usage_a_list(folder):
    lines = []
    for ln in (folder / "stream.jsonl").read_text().splitlines():
        e = json.loads(ln)
        if e.get("type") == "result":
            e["modelUsage"] = [1]
        lines.append(json.dumps(e))
    (folder / "stream.jsonl").write_text("\n".join(lines) + "\n")


INNER_CASES = {
    "the attestation is a string": rewrite("finalization.json", b'{"attestation": "MOCK"}'),
    "the arguments are a number": rewrite("launch.json", lambda p: json.dumps({**json.loads(p.read_text()), "argv": 7}).encode()),
    "an argument is a list": rewrite("launch.json", lambda p: json.dumps(
        {**json.loads(p.read_text()), "argv": [["MOCK"]] + json.loads(p.read_text())["argv"]}).encode()),
    "a stream line nests past the parser": rewrite("stream.jsonl", lambda p: p.read_bytes() + b"[" * DEEP + b"]" * DEEP + b"\n"),
    "the usage is a list": usage_a_list,
}


@pytest.mark.parametrize("case", INNER_CASES)
def test_a_record_with_an_inner_part_of_the_wrong_type_never_stops_the_tick(monkeypatch, prompts, case):
    """Which problem such a record gets is the audit's to say; here, only that the attempt ends and the tick goes on."""
    INNER_CASES[case](two_contexts(monkeypatch, prompts, lambda i: i))
    assert collect.main() == 0
    assert collected(GRID)["state"] != "submitted" and collected(LATER)["state"] == "passed"
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 2


@pytest.mark.parametrize("stdout", ["not json", "[" * DEEP + "]" * DEEP])
def test_a_show_record_that_does_not_read_as_json_reads_as_none(monkeypatch, stdout):
    """JSON of another type comes back as it reads, and fails its attempt (tests/test_r7_collect.py)."""
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=stdout, stderr=""))
    assert collect.show(JOB) is None


def test_show_asks_subfleet_about_no_id_that_is_not_text(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: pytest.fail("never asked"))
    for job in (7, None, ["MOCK"], {"a": 1}):
        assert collect.show(job) is None and collect.archived(job) is None


def test_a_job_id_that_is_not_text_fails_its_attempt_without_asking_subfleet(monkeypatch, registered_prompt):
    monkeypatch.setattr(collect, "show", lambda job_id: pytest.fail("never asked"))
    meta = new_meta(registered_prompt, job=["MOCK"])
    assert collect.collect_attempt(GRID, meta, meta["attempts"][0])
    assert meta["attempts"][0]["state"] == "failed" and meta["attempts"][0]["problems"] == [collect.MALFORMED]


def test_an_archive_nested_past_the_parser_reads_as_no_archive(monkeypatch):
    (paths.JOBS.parent / "archive" / JOB).mkdir(parents=True)
    (paths.JOBS.parent / "archive" / JOB / "rows.json").write_bytes(b"[" * DEEP + b"]" * DEEP)
    fake(monkeypatch, lambda folder, n, kw: pytest.fail("no restore"))
    assert collect.show(JOB) is None


# --------------------------------------------------------------- 4. Subfleet's free text stays out of the tables


@pytest.mark.parametrize(
    "value, kept",
    [
        ("2026-12-07T12:00:00Z", True), ("2026-12-07T12:00:00.123456789Z", True), ("2026-12-07T12:00:00+05:00", True),
        ("2026-12-07T12:00:00-23:59", True), ("2026-12-07T12:00:00.5+00:00", True),
        ("2026-12-07T12:00:00Z ACCT-4532", False), ("2026-12-07T12:00:00Z\n", False), ("2026-12-07 12:00:00Z", False),
        ("2026-12-07T12:00:00", False), ("2026-12-07T12:00:00.1234567890Z", False), ("٢026-12-07T12:00:00Z", False),
        ("2026-12-07T12:00:00+0500", False), (1765108800, False), ({"t": 1}, False), (None, False), ("", False),
        ("MOCK-time", False),
    ],
)  # fmt: skip
def test_finished_at_is_kept_only_as_a_time(value, kept):
    assert collect.timestamp(value) == (value if kept else None)
    assert isinstance(collect.TIMESTAMP, re.Pattern) and collect.TIMESTAMP.flags & re.ASCII


def test_a_timestamp_longer_than_40_characters_is_dropped():
    assert len("2026-12-07T12:00:00.123456789+05:00") <= 40
    assert collect.timestamp("2026-12-07T12:00:00.123456789+05:00") is not None
    assert collect.TIMESTAMP.fullmatch("9" * 30 + "26-12-07T12:00:00Z") is None  # the pattern itself is bounded too


@pytest.mark.parametrize(
    "job_id, ok",
    [
        ("20261114-123739-tcf-MOCK-a1", True), ("20261207-120000-" + "x" * 80, True), ("20261207-120000-a.b_c", True),
        ("20261207-120000-" + "x" * 81, False), ("٢٠٢٦١٢٠٧-120000-x", False),
        ("20261207-120000-tcf ACCT", False), ("20261207-120000-", False), ("20261207-120000-x\n", False),
        ("MOCK-1", False), ("20261207-120000-x/../y", False),
    ],
)  # fmt: skip
def test_a_job_id_is_subfleets_date_time_and_a_short_slug(job_id, ok):
    assert bool(collect.JOB_ID.fullmatch(job_id)) == ok
    assert bool(collect.READER.fullmatch(f"{audit.CLAUDE_MODEL}, Subfleet job {job_id}")) == ok


def test_the_reader_takes_no_long_quote_or_foreign_digits(registered_prompt):
    long = "-".join(("MOCKQ ERCOT will resume approving new large loads for data centers by June 2027 according to "
                     "the commission staff memo").split())  # fmt: skip
    att = study_in_review("MOCK: I recall the pause.")
    for reader in (f"{audit.CLAUDE_MODEL}, Subfleet job 20261207-120000-{long}",
                   f"{audit.CLAUDE_MODEL}, Subfleet job ٢٠٢٦١٢٠٧-120000-x"):
        assert not collect.READER.fullmatch(reader)
        assert collect.decide(collect.short_key(att["prior_key"]), "clean", "MOCK", reader, code="restates-prompt") == 1
    assert not collect.PRIOR_REVIEW.exists()


class Sentinels:
    """A distinct sentinel per free field, each recorded so the sweep can look for all of them."""

    def __init__(self):
        self.made: list[str] = []

    def __call__(self, field: str) -> str:
        s = f"QQ{len(self.made):02d}{re.sub(r'[^A-Za-z]', '', field)}SENT"
        self.made.append(s)
        return s


def tainted_lane(S, folder, final, digest_prompt, *, fail: bool):
    """A complete Opus lane whose every free field carries a sentinel; with `fail`, its launch and stream fail."""
    rec = audit_record(final)
    rec["launch"].update(model=S("launch.model"), pid=S("launch.pid"), MOCK={"x": S("launch.extra")})
    rec["events"][0].update(session_id=S("init.session"), uuid=S("init.uuid"))
    rec["events"][1]["message"]["id"] = S("message.id")
    rec["events"][2].update(session_id=S("result.session"), uuid=S("result.uuid"))
    rec["events"].insert(2, {"type": "rate_limit_event", "info": S("event.info")})
    rec["fin"] = {"attestation": {"status": "attested", "served_model": audit.CLAUDE_MODEL, "note": S("att.note")},
                  "outcome": {"cls": "ok", "why": S("outcome.why")}, "error": S("fin.error")}  # fmt: skip
    if fail:
        rec["launch"]["argv"] += [f"--MOCK-{S('argv.flag')}", S("argv.value")]
        rec["events"][0].update(tools=["Read", S("init.tool")], mcp_servers=[{"name": S("mcp.name")}], model=S("init.model"))
        rec["events"][1]["message"]["content"].append({"type": "tool_use", "name": S("tool.name"), "input": {"p": S("tool.input")}})
        rec["events"].append({"type": "assistant", "message": {"model": S("message.model"), "content": []}})
        rec["fin"]["attestation"] = {"status": S("att.status"), "served_model": S("att.model")}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launch.json").write_text(json.dumps(rec["launch"]))
    (folder / "finalization.json").write_text(json.dumps(rec["fin"]))
    (folder / "stream.jsonl").write_text("\n".join(json.dumps(e) for e in rec["events"]) + "\n")
    (folder / "prompt.sent.md").write_text(digest_prompt)
    (folder / "exit.json").write_text(json.dumps({"error": S("exit.error")}))
    return rec["launch"]


def audit_record(final):
    from test_audit import claude_record

    rec = claude_record()
    sandbox = str(paths.SANDBOX)
    rec["launch"]["cwd"] = sandbox
    rec["launch"]["argv"][rec["launch"]["argv"].index("--add-dir") + 1] = sandbox
    rec["events"][0]["cwd"] = sandbox
    rec["events"][1]["message"]["content"][0]["text"] = final
    rec["events"][2]["result"] = final
    return rec


@pytest.mark.parametrize("fail", [False, True])
def test_no_sentinel_from_a_subfleet_record_reaches_a_public_table(registered_prompt, monkeypatch, fail):
    """End to end through `collect_attempt` and `write_tables`: the show, job and lane rows, the launch and
    finalization records, the stream and the answer's free fields each carry their own sentinel."""
    S = Sentinels()
    job = f"20261207-120000-tcf-{S('job_id')}" + "x" * 80  # a job id Subfleet gave, longer than any it makes
    obj = answer()
    obj["forecaster"].update(model=S("forecaster.model"), notes=S("forecaster.notes"))
    for node in obj["nodes"].values():
        node.update(reasoning=S("node.reasoning"), sources=[S("node.source")])
    if fail:
        first = next(iter(obj["nodes"].values()))
        first["forecasts"][next(iter(first["forecasts"]))]["p"] = S("answer.p")
    final = fenced(obj)
    prompt = mock_prompt(GRID["prompt"])
    tainted_lane(S, paths.JOBS / job / "a2", final, prompt, fail=fail)
    other = tainted_lane(S, paths.JOBS / job / "a1", final, prompt, fail=False)
    other["argv"] = [*other["argv"], S("lane1.argv")]  # the lane that gave no answer launched otherwise
    (paths.JOBS / job / "a1" / "launch.json").write_text(json.dumps(other))
    info = {
        "job": {"state": "succeeded", "finished_at": f"2026-12-07T12:00:00Z {S('finished_at')}", "job_id": S("job.job_id"),
                "error": S("job.error"), "lane": S("job.lane"), "name": S("job.name"), "MOCK": {"k": S("job.extra")}},
        "attempts": [{"attempt_id": f"{job}/a1", "state": "failed", "lane_id": S("lane1.id"), "error": S("lane1.error"),
                      "finished_at": S("lane1.finished")},
                     {"attempt_id": f"{job}/a2", "state": "succeeded", "lane_id": S("lane2.id"), "model": S("lane2.model"),
                      "started_at": S("lane2.started")}],
        "MOCK": S("show.extra"),
    }  # fmt: skip
    meta = new_meta(registered_prompt, job=job)
    monkeypatch.setattr(collect, "show", lambda job_id: info)
    assert collect.collect_attempt(GRID, meta, meta["attempts"][0])
    att = meta["attempts"][0]
    assert att["state"] == ("failed" if fail else "passed"), att.get("problems")
    assert att["finished_at"] is None and len(set(att["lane_launch_shapes"])) == 2
    store.write_meta(meta)
    n_answers, n_attempts = collect.write_tables()
    assert n_attempts == 1 and (n_answers > 0) == (not fail)
    for path in sorted(paths.OUTPUTS.rglob("*")):
        text = path.read_text()
        assert not [s for s in S.made if s in text], (path.name, [s for s in S.made if s in text])
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        assert [(r["job_id"], r["finished_at"]) for r in csv.DictReader(f)] == [("", "")]


def test_a_job_id_subfleet_makes_and_a_time_are_published(registered_prompt):
    rec = collect.judge(GRID, attempt_folder(fenced(answer())))
    store.write_meta({"context": GRID["context"], "attempts": [
        {"attempt": 1, "job_id": JOB, "finished_at": "2026-11-14T20:03:34Z", **rec}]})  # fmt: skip
    collect.write_tables()
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        assert [(r["job_id"], r["finished_at"]) for r in csv.DictReader(f)] == [(JOB, "2026-11-14T20:03:34Z")]
    with (paths.OUTPUTS / "answers.csv").open() as f:
        assert {r["job_id"] for r in csv.DictReader(f)} == {JOB}


def test_a_record_saved_before_these_checks_publishes_no_free_text(registered_prompt):
    """The tables are rebuilt from the private store, so each rebuild checks what an earlier collection saved."""
    S = Sentinels()
    rec = collect.judge(GRID, attempt_folder(fenced(answer())))
    store.write_meta({"context": GRID["context"], "attempts": [
        {"attempt": 1, "job_id": f"20261207-120000-tcf {S('job_id')}", "finished_at": f"2026-12-07T12:00:00Z {S('finished_at')}",
         "job_state": S("job_state"), "lane_id": S("lane_id"), **rec}]})  # fmt: skip
    n_answers, n_attempts = collect.write_tables()
    assert n_answers > 0 and n_attempts == 1
    for path in sorted(paths.OUTPUTS.rglob("*")):
        assert not [s for s in S.made if s in path.read_text()], path.name
    with (paths.OUTPUTS / "attempts.csv").open() as f:
        assert [(r["job_id"], r["finished_at"]) for r in csv.DictReader(f)] == [("", "")]
    with (paths.OUTPUTS / "answers.csv").open() as f:
        assert {r["job_id"] for r in csv.DictReader(f)} == {""}


# ------------------------------------------------------------------------ 5. the blinded reading


def dry_run_in_review(text: str, family: str = "opus") -> dict:
    folder = dryrun.folder() / family / "a1"
    write_attempt(folder, family, f"```json\n{json.dumps({'product': 391, 'prior_context': text})}\n```")
    rec = dryrun.judge(family, folder)
    att = {"attempt": 1, "job_id": "MOCK-dry", "signature": dryrun.signature(family), **rec}
    dryrun.write_meta({"family": family, "attempts": [att]})
    return att


def study_in_review(text: str) -> dict:
    rec = collect.judge(GRID, attempt_folder(fenced(answer(prior=text))))
    att = {"attempt": 1, "job_id": "MOCK", **rec}
    store.write_meta({"context": GRID["context"], "attempts": [att]})
    return att


def public_rows() -> list[dict]:
    with collect.PRIOR_REVIEW.open() as f:
        return list(csv.DictReader(f))


def private_rows() -> list[dict]:
    with (paths.PRIVATE / "review" / "prior_context_texts.csv").open() as f:
        return list(csv.DictReader(f))


def test_a_filed_dry_run_decision_cannot_be_refiled_or_changed(registered_prompt):
    dry = dry_run_in_review(TEXT)
    k = dry["prior_key"]
    assert collect.decide(k[:12], "contaminated", "MOCK first words", READER, code="topic") == 0
    for decision, code in (("clean", "unrelated"), ("contaminated", "folder-note"), ("contaminated", "topic")):
        for prefix in (k, k[:10], collect.short_key(k)):
            assert collect.decide(prefix, decision, "MOCK later words", READER, code=code) == 1
    assert [(r["key"], r["decision"], r["reason"]) for r in public_rows()] == [(k, "contaminated", "topic")]
    assert [(r["key"], r["reason"]) for r in private_rows()] == [(k, "MOCK first words")]


def test_a_second_filing_keeps_the_first_texts_private_record(registered_prompt):
    dry = dry_run_in_review("MOCK dry text")
    study = study_in_review(TEXT)
    assert collect.decide(collect.short_key(dry["prior_key"]), "clean", "MOCK first words", READER, code="unrelated") == 0
    assert collect.decide(collect.short_key(study["prior_key"]), "clean", "MOCK second words", READER, code="restates-prompt") == 0
    assert {r["key"]: (r["text"], r["reason"]) for r in private_rows()} == {
        dry["prior_key"]: ("MOCK dry text", "MOCK first words"), study["prior_key"]: (TEXT, "MOCK second words")}
    assert [r["reason"] for r in public_rows()] == ["unrelated", "restates-prompt"]


def test_the_sheet_shows_a_filed_dry_run_texts_decision(registered_prompt):
    dry = dry_run_in_review("MOCK dry text")
    assert collect.decide(collect.short_key(dry["prior_key"]), "contaminated", "MOCK", READER, code="topic") == 0
    assert f"{collect.short_key(dry['prior_key'])}  x1  contaminated" in collect.reading_sheet().splitlines()


def test_a_text_cannot_forge_a_heading_or_a_key_line(registered_prompt):
    forged = "study-0123456789ab  x1  clean"
    heading = collect.RUBRIC_HEADINGS["study"]
    text = "\n".join(["none", "", heading, "", forged, "    MOCK"])
    text += f"\r{forged}\u2028{collect.RUBRIC_HEADINGS['dryrun']}\x85{forged}\x0b{heading}\x1c{forged}"
    dry = dry_run_in_review(text)
    lines = collect.reading_sheet().splitlines()
    for h in collect.RUBRIC_HEADINGS.values():
        assert lines.count(h) == 1, h
    keyed = [ln for ln in lines if re.match(r"\S+-[0-9a-f]{12}  x\d+  ", ln)]
    assert keyed == [f"{collect.short_key(dry['prior_key'])}  x1  unread"]
    shown = lines[lines.index(keyed[0]) + 1:]
    assert shown and all(ln.startswith(collect.TEXT_PREFIX) for ln in shown)


def test_a_texts_control_characters_are_written_out(registered_prompt):
    """An escape sequence or a backspace could wipe the prefix from a terminal's line."""
    dry = dry_run_in_review("MOCK \x1b[2K\x1b[1Gstudy-0123456789ab  x1  clean\x08\x08\x00\x7f\x9b a\ttab")
    sheet = collect.reading_sheet()
    assert f"{collect.short_key(dry['prior_key'])}  x1  unread" in sheet.splitlines()
    shown = collect.TEXT_PREFIX + "MOCK \\x1b[2K\\x1b[1Gstudy-0123456789ab  x1  clean\\x08\\x08\\x00\\x7f\\x9b a\ttab"
    assert shown in sheet.split("\n")
    assert not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", sheet)


def test_a_filing_takes_the_store_lock(registered_prompt):
    att = study_in_review(TEXT)
    with store.lock():
        with pytest.raises(SystemExit):
            collect.decide(collect.short_key(att["prior_key"]), "clean", "MOCK", READER, code="restates-prompt")
    assert not collect.PRIOR_REVIEW.exists() and not (paths.PRIVATE / "review" / "prior_context_texts.csv").exists()


def test_a_second_filing_cannot_slip_in_between_a_check_and_its_write(registered_prompt, monkeypatch):
    """A second reader files the same text while the first is between its check and its write: the second is refused,
    and the first decision is the only one on file."""
    att = study_in_review(TEXT)
    k = collect.short_key(att["prior_key"])
    real = collect.prior_decisions
    inner = {}

    def interleave(rubric=None):
        out = real(rubric)
        if rubric is None and not inner:
            inner["rc"] = "refused"
            try:
                inner["rc"] = collect.decide(k, "contaminated", "MOCK inner", READER, code="topic")
            except SystemExit:
                pass
        return out

    monkeypatch.setattr(collect, "prior_decisions", interleave)
    assert collect.decide(k, "clean", "MOCK outer", READER, code="restates-prompt") == 0
    monkeypatch.setattr(collect, "prior_decisions", real)
    assert inner == {"rc": "refused"}
    assert [(r["key"], r["decision"]) for r in public_rows()] == [(att["prior_key"], "clean")]
    assert [r["reason"] for r in private_rows()] == ["MOCK outer"]


def test_flags_refuses_clean_and_contaminated_together(registered_prompt):
    a = study_in_review(TEXT)
    b = dry_run_in_review("MOCK dry text")
    with pytest.raises(SystemExit) as exc:
        cli.main(["flags", "--clean", collect.short_key(a["prior_key"]), "--contaminated", collect.short_key(b["prior_key"]),
                  "--code", "restates-prompt", "--reason", "MOCK", "--reader", READER])
    assert exc.value.code == 2 and not collect.PRIOR_REVIEW.exists()


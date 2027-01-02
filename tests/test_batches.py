"""Sending, collecting and grading, against a MOCK provider."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from mock import API, answer, fenced, finished, keys_of, reply

from cutoff import batches, cli, design, paths, providers, registration
from cutoff.jump import KEYS


@pytest.fixture(autouse=True)
def study(tmp_path, monkeypatch):
    """MOCK prompts with their own table. tests/test_registration.py tests the registration itself."""
    monkeypatch.setattr(registration, "check", lambda: None)
    real = paths.DESIGN
    monkeypatch.setattr(paths, "DESIGN", tmp_path / "design")
    paths.DESIGN.mkdir()
    (paths.DESIGN / "contexts.csv").write_bytes((real / "contexts.csv").read_bytes())
    (paths.PRIVATE / "prompts").mkdir(parents=True)
    with (paths.DESIGN / "prompts.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "bytes", "sha256"])
        for p in sorted({c["prompt"] for c in batches.contexts().values()}):
            text = f"MOCK prompt {p}"
            (paths.PRIVATE / "prompts" / f"{p}.md").write_text(text)
            w.writerow([p, 30_000, hashlib.sha256(text.encode()).hexdigest()])


def send(model, api, cap=10_000.0, limit=None):
    return batches.send(model, cap, "MOCK-org", limit, api)


def test_a_run_goes_first_batch_then_rest_then_closes():
    for model in design.MODELS:
        api = API(model)
        assert "sent 14 of 14 open contexts" in send(model, api)
        assert send(model, api) == f"{model}: nothing to send"  # the rest waits for the first batch
        batches.collect(model, api=api)
        assert "sent 210 of 210 open contexts" in send(model, api)
        batches.collect(model, api=api)
        assert send(model, api) == f"{model}: nothing to send"
        assert batches.open_contexts(model) == [] == batches.waiting()
        sent = [x["custom_id"] for lines in api.sent.values() for x in lines]
        assert sorted(sent) == sorted(c for c, r in batches.contexts().items() if r["model"] == model)
    assert len(batches.attempts()) == 896
    assert len(batches.answers()) == 3 * (128 * 6 + 768)


def test_the_request_carries_the_registered_prompt_model_effort_and_nothing_else():
    for model, m in design.MODELS.items():
        api = API(model)
        send(model, api)
        for line in api.sent[f"MOCK-{model}-1"]:
            prompt = f"MOCK prompt {batches.contexts()[line['custom_id']]['prompt']}"
            message = [{"role": "user", "content": prompt}]
            if m["provider"] == "anthropic":
                assert line["params"] == {"model": m["id"], "max_tokens": 64_000, "thinking": {"type": "adaptive"},
                                          "output_config": {"effort": "medium"}, "messages": message}  # fmt: skip
            else:
                assert (line["method"], line["url"]) == ("POST", "/v1/responses")
                assert line["body"] == {"model": m["id"], "max_output_tokens": 64_000, "reasoning": {"effort": "max"},
                                        "input": message, "store": False}  # fmt: skip


@pytest.mark.parametrize("model", design.MODELS)
def test_three_failed_answers_close_a_context_and_lost_replies_never_do(model):
    first = [c["context"] for c in batches.choose(model)]
    bad, lost = first[0], first[1]
    script = lambda c: ("answer", "MOCK") if c == bad else ("none", "") if c == lost else ("answer", fenced(answer(keys_of(c))))  # noqa: E731
    api = API(model, script)
    send(model, api)
    batches.collect(model, api=api)
    for _ in range(2):  # the lost context holds the rest back until it comes back
        assert [c["context"] for c in batches.choose(model)] == [lost]
        send(model, api)
        batches.collect(model, api=api)
    api.script = lambda c: ("answer", "MOCK") if c == bad else ("answer", fenced(answer(keys_of(c))))
    while batches.choose(model):
        send(model, api)
        batches.collect(model, api=api)
    mine = [a for a in batches.attempts() if a["context"] == bad]
    assert [a["state"] for a in mine] == ["failed"] * 3 and {a["problem"] for a in mine} == {"no JSON object"}
    assert [a["state"] for a in batches.attempts() if a["context"] == lost] == ["none"] * 3 + ["passed"]
    assert batches.open_contexts(model) == []


def test_the_rest_stays_back_when_too_few_first_answers_pass():
    first = [c["context"] for c in batches.choose("sol61")]
    api = API("sol61", lambda c: ("answer", "MOCK") if c in first[:3] else ("answer", fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api=api)
    with pytest.raises(SystemExit, match="11 of 14"):
        send("sol61", api)


def test_twelve_first_answers_are_enough():
    first = batches.choose("sol61")
    grid, alone = ([c["context"] for c in first if c["arm"] == arm] for arm in ("grid", "alone"))
    bad = {grid[0], alone[0]}
    api = API("sol61", lambda c: ("answer", "MOCK") if c in bad else ("answer", fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api=api)
    assert "sent 212 of 212" in send("sol61", api)


def test_eleven_first_answers_are_too_few():
    first = batches.choose("sol61")
    bad = [c["context"] for c in first if c["arm"] == "alone"][:3]
    api = API("sol61", lambda c: ("answer", "MOCK" if c in bad else fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api=api)
    with pytest.raises(SystemExit, match="11 of 14 first answers passed, 2 of 2 in the grid"):
        send("sol61", api)


def test_a_model_with_no_grid_answer_goes_no_further():
    api = API("sol61", lambda c: ("answer", "MOCK" if "_grid_" in c else fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api=api)
    with pytest.raises(SystemExit, match="12 of 14 first answers passed, 0 of 2 in the grid"):
        send("sol61", api)


@pytest.mark.parametrize("said, want", [(None, ""), ("none", ""), (" None. ", ""), ("", ""), ("N/A", "N/A"), ("MOCK: I know a count", "MOCK: I know a count"), (["MOCK"], '["MOCK"]')])
def test_a_note_says_something_or_nothing(said, want):
    context = batches.contexts()["opus-1_opus55_grid_r1"]
    text = fenced(answer(notes=said))
    assert batches.note(text) == want
    row = batches.grade(providers.read_anthropic(reply("opus55", context["context"], text)), context)[0]
    assert (row["state"], row["note"]) == ("passed", "some" if want else "none")
    assert batches.note(fenced({"forecaster": "MOCK", "nodes": {}})) == batches.note(fenced({"nodes": {}})) == ""


@pytest.mark.parametrize("cap", [float("nan"), float("inf"), 0, -5])
def test_a_cap_must_be_a_positive_number(cap):
    with pytest.raises(SystemExit, match="cap must be"):
        send("opus55", API("opus55"), cap=cap)


def test_nothing_goes_out_on_another_organizations_key():
    api = API("opus55", org="MOCK-other")
    with pytest.raises(SystemExit, match="organization"):
        send("opus55", api)
    assert api.sent == {} and batches.sent() == []


def test_an_unregistered_design_sends_nothing(monkeypatch):
    def refuse():
        raise SystemExit("MOCK not registered")

    monkeypatch.setattr(registration, "check", refuse)
    api = API("opus55")
    with pytest.raises(SystemExit, match="MOCK not registered"):
        send("opus55", api)
    assert api.sent == {}


def test_a_send_takes_only_what_fits_under_the_cap_if_every_reply_runs_to_its_limit():
    """The providers' bill, at the worst, never passes the cap, whatever mix of models and batches is out."""
    limit = (31_000, design.MAX_OUTPUT_TOKENS, 0, 0, 31_000)  # 30,000 bytes is at most 30,000 tokens, and 1,000 frame them
    api = {m: API(m) for m in design.MODELS}
    for a in api.values():
        a.tokens = limit
    one = batches.ceiling(next(c for c in batches.contexts().values() if c["model"] == "sol61"))
    assert one == pytest.approx((31_000 * 1.25 + 64_000 * 5) / 1e6)
    cap = 20.5 * one
    assert "sent 14 of 14" in send("sol61", api["sol61"], cap)
    assert "sent 6 of 14" in send("sol62", api["sol62"], cap)  # sol61's batch is still out
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", api["sol62"], cap)
    for m in ("sol61", "sol62"):
        batches.collect(m, api=api[m])
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", api["sol62"], cap)
    assert 19 * one < batches.spent("sol61") + batches.spent("sol62") <= cap
    assert "sent 14 of 14" in send("opus55", api["opus55"], 15 * batches.ceiling(batches.choose("opus55")[0]))


def test_cheap_replies_free_room_under_the_cap():
    api = API("sol61")
    cap = 14.5 * batches.ceiling(batches.choose("sol61")[0])
    send("sol61", api, cap)
    batches.collect("sol61", api=api)
    assert "sent 14 of 210" in send("sol61", api, cap)


def test_two_sends_at_once_cannot_both_go_out(monkeypatch, tmp_path):
    class Second(API):
        """Another send starts while this one is talking to the provider, here or from another private folder."""

        def send(self, lines):
            for folder in (paths.PRIVATE, tmp_path / "other"):
                with monkeypatch.context() as m:
                    m.setattr(paths, "PRIVATE", folder)
                    for act in (lambda: send("opus55", other), lambda: batches.collect("opus55", api=other)):
                        with pytest.raises(SystemExit, match="another send or collect"):
                            act()
            with monkeypatch.context() as m:  # another checkout that uses this private folder
                m.setattr(paths, "OUTPUTS", tmp_path / "outputs")
                with pytest.raises(SystemExit, match="another send or collect"):
                    send("opus55", other)
            return super().send(lines)

    other, api = API("opus55"), Second("opus55")
    send("opus55", api)
    assert other.sent == {} and len(batches.sent()) == 1


@pytest.mark.parametrize("last", ["raw results", "record", "batches.csv", "answers.csv"])
def test_a_crash_while_collecting_pays_for_nothing_twice(monkeypatch, last):
    """The collection stops right after it writes `last`."""
    api, write, log = API("sol61"), batches._write, batches._log
    send("sol61", api)
    started = []

    def crash(path, text):
        write(path, text)
        if path.parent.name == "raw":
            started.append(1)
            if last == "raw results":
                raise KeyboardInterrupt
        elif started and path.name == last:
            raise KeyboardInterrupt

    def logged(record):
        log(record)
        if last == "record":
            raise KeyboardInterrupt

    monkeypatch.setattr(batches, "_write", crash)
    monkeypatch.setattr(batches, "_log", logged)
    with pytest.raises(KeyboardInterrupt):
        batches.collect("sol61", api=api)
    monkeypatch.setattr(batches, "_write", write)
    monkeypatch.setattr(batches, "_log", log)
    batches.collect("sol61", api=api)
    assert "sent 210 of 210" in send("sol61", api)
    assert sum(a["state"] == "passed" for a in batches.attempts()) == 14
    sent = [x["custom_id"] for lines in api.sent.values() for x in lines]
    assert len(sent) == len(set(sent)) == 224


def test_a_copy_without_the_private_store_keeps_its_tables_and_sends_nothing():
    api = API("sol61")
    send("sol61", api)
    batches.collect("sol61", api=api)
    before = (paths.OUTPUTS / "attempts.csv").read_bytes()
    (paths.PRIVATE / "batches.jsonl").unlink()
    with pytest.raises(SystemExit, match="not the study's own store"):
        send("sol61", api)
    assert (paths.OUTPUTS / "attempts.csv").read_bytes() == before


@pytest.mark.parametrize(
    "change",
    [
        lambda x: [],
        lambda x: x[:3],  # before the last send
        lambda x: x[:4],  # without its batch
        lambda x: x[:2] + x[3:],  # without the first results
        lambda x: [y.replace("MOCK-sol61-2", "MOCK") for y in x],
        lambda x: [x[0].replace("_grid_r1", "_grid_r2", 1)] + x[1:],  # a context twice
        lambda x: x[:3] + [x[3].replace('"sol61"', '"opus55"', 1)] + x[4:],
    ],
)
def test_an_old_edited_or_foreign_record_sends_nothing(change):
    api, log = API("sol61"), paths.PRIVATE / "batches.jsonl"
    send("sol61", api)
    batches.collect("sol61", api=api)
    send("sol61", api)
    lines = log.read_text().splitlines(keepends=True)
    assert len(lines) == 5 and change(lines) != lines
    before = [(paths.OUTPUTS / n).read_bytes() for n in ("batches.csv", "attempts.csv", "answers.csv")]
    log.write_text("".join(change(lines)))
    for act in (lambda: send("sol61", api), lambda: batches.collect("sol61", api=api)):
        with pytest.raises(SystemExit, match="not the study's own store"):
            act()
    assert before == [(paths.OUTPUTS / n).read_bytes() for n in ("batches.csv", "attempts.csv", "answers.csv")]
    log.write_text("".join(lines))
    assert batches.collect("sol61", api=api)


@pytest.mark.parametrize("how", ["gone", "shorter"])
def test_results_that_go_missing_or_change_stop_everything(how):
    api = API("sol61")
    send("sol61", api)
    batches.collect("sol61", api=api)
    raw = next((paths.PRIVATE / "raw").iterdir())
    kept, before = raw.read_text(), (paths.OUTPUTS / "answers.csv").read_bytes()
    raw.unlink() if how == "gone" else raw.write_text(kept[: kept.rindex("\n", 0, -1) + 1])
    for act in (lambda: send("sol61", api), lambda: batches.collect("opus55", api=API("opus55"))):
        with pytest.raises(SystemExit, match="is missing or has changed"):
            act()
    assert (paths.OUTPUTS / "answers.csv").read_bytes() == before
    raw.write_text(kept)
    assert "sent 210 of 210" in send("sol61", api)


def test_another_private_folder_cannot_start_a_second_history(monkeypatch, tmp_path):
    send("sol61", API("sol61"))  # not collected, so outputs/ holds no attempt yet
    monkeypatch.setattr(paths, "PRIVATE", tmp_path / "other")
    with pytest.raises(SystemExit, match="not the study's own store"):
        send("sol61", API("sol61"))


@pytest.mark.parametrize(
    "extra, match",
    [
        ([{"send": 1, "contexts": []}], "names a send twice"),
        ([{"send": 1, "batch": "none"}], "a second batch"),
        ([{"send": 1, "batch": "MOCK-opus55-1"}], "a second batch"),
        ([{"send": 2, "model": "opus55", "at": "MOCK", "contexts": []}, {"send": 2, "batch": "none"}, {"send": 2, "batch": "MOCK"}], "a second batch"),
        ([{"send": 7, "batch": "MOCK"}], "a send it does not hold"),
        ([{"send": 2, "model": "opus55", "at": "MOCK", "contexts": []}, {"send": 2, "batch": "MOCK-opus55-1"}], "names a batch twice"),
        ([{"send": 1, "raw": "MOCK"}, {"send": 1, "raw": "MOCK"}], "results twice"),
        ([{"send": 1, "resend": ["opus-1_opus55_grid_r1"]}], "that its send does not hold"),
    ],
)
def test_a_record_that_contradicts_itself_stops_everything(extra, match):
    send("opus55", API("opus55"))
    with (paths.PRIVATE / "batches.jsonl").open("a") as f:
        f.writelines(json.dumps(x) + "\n" for x in extra)
    with pytest.raises(SystemExit, match=match):
        send("sol61", API("sol61"))


def test_a_line_cut_short_by_a_crash_stops_everything_until_it_is_deleted():
    api, log = API("sol61"), paths.PRIVATE / "batches.jsonl"
    send("sol61", api)
    batches.collect("sol61", api=api)
    whole = log.read_text()
    before = "".join(whole.splitlines(keepends=True)[:2])
    (paths.OUTPUTS / "record.jsonl").write_text(before)  # the crash came before the copy
    log.write_text(whole[:-20])
    with pytest.raises(SystemExit, match="line 3 of .* is broken"):
        batches.collect("sol61", api=api)
    log.write_text(before)  # as OPERATING.md says
    assert "14 passed" in batches.collect("sol61", api=api)[0] and log.read_text() == whole


def test_a_line_that_lost_only_its_line_break_is_mended():
    api, log = API("sol61"), paths.PRIVATE / "batches.jsonl"
    send("sol61", api)
    batches.collect("sol61", api=api)
    log.write_text(log.read_text()[:-1])
    (paths.OUTPUTS / "record.jsonl").write_text("".join(log.read_text().splitlines(keepends=True)[:2]))
    assert batches.collect("sol61", api=api) == [] and "sent 210 of 210" in send("sol61", api)
    assert [len(json.loads(x)) for x in log.read_text().splitlines()] == [4, 2, 2, 4, 2]


@pytest.mark.parametrize("when", ["organization", "send"])
def test_a_record_lost_during_a_send_stops_it_and_its_copy_brings_it_back(when):
    log = paths.PRIVATE / "batches.jsonl"

    class Loses(API):
        lose = None

        def organization(self):
            if self.lose == "organization":
                log.unlink()
            return super().organization()

        def send(self, lines):
            if self.lose == "send":
                log.unlink()
            return super().send(lines)

    api = Loses("sol61")
    send("sol61", api)
    batches.collect("sol61", api=api)
    api.lose = when
    for _ in range(2):
        with pytest.raises(SystemExit, match="not the study's own store"):
            send("sol61", api)
    assert not log.exists() and len(api.sent) == (1 if when == "organization" else 2) and len(batches.attempts()) == 14
    log.write_text((paths.OUTPUTS / "record.jsonl").read_text())
    api.lose = None
    if when == "send":  # the copy was made before the batch went out, so it holds the send's contexts
        with pytest.raises(SystemExit, match="broke off"):
            send("sol61", api)
        with log.open("a") as f:
            f.write(json.dumps({"send": 2, "batch": "MOCK-sol61-2"}) + "\n")
        assert "210 passed" in batches.collect("sol61", api=api)[0]
    else:
        assert "sent 210 of 210" in send("sol61", api)
    sent = [x["custom_id"] for lines in api.sent.values() for x in lines]
    assert len(sent) == len(set(sent)) == 224


@pytest.mark.parametrize("act, nth, out", [("send", 1, 1), ("send", 2, 1), ("send", 3, 2), ("collect", 1, 1), ("collect", 2, 1)])
def test_a_record_lost_while_the_tables_are_written_keeps_its_copy(monkeypatch, act, nth, out):
    """`send` writes the tables as it starts, before the batch goes out and after it has, and `collect` as it starts and
    after each batch. The record goes in the middle of one of these."""
    api, log, made, row = API("sol61"), paths.PRIVATE / "batches.jsonl", [], batches._row
    send("sol61", api)
    if act == "send":
        batches.collect("sol61", api=api)
    act = {"send": lambda: send("sol61", api), "collect": lambda: batches.collect("sol61", api=api)}[act]

    def lose(b):  # the first row of the tables' nth writing, after the record is read and before its copy is written
        made.extend([1] if b["send"] == 1 else [])
        if len(made) == nth and log.exists() and not held:
            held.append(log.read_text())
            log.unlink()
        return row(b)

    held = []
    monkeypatch.setattr(batches, "_row", lose)
    try:
        act()
    except SystemExit as e:
        assert "not the study's own store" in str(e)
    monkeypatch.setattr(batches, "_row", row)
    for again in (lambda: send("sol61", api), lambda: batches.collect("sol61", api=api)):
        with pytest.raises(SystemExit, match="not the study's own store"):
            again()
    assert len(api.sent) == out and (paths.OUTPUTS / "record.jsonl").read_text() == held[0]
    sent = {x["custom_id"] for lines in api.sent.values() for x in lines}
    assert sent <= {c for b in batches.ledger(held[0]) for c in b["contexts"]}  # nothing went out that the copy lacks


def test_a_person_can_take_an_earlier_download():
    api = Odd("sol61")
    send("sol61", api)
    api.change = unlisted
    batches.collect("sol61", api=api)
    whole = next((paths.PRIVATE / "raw").iterdir()).read_text()
    api.change = dropped
    batches.collect("sol61", api=api)
    with (paths.PRIVATE / "batches.jsonl").open("a") as f:
        f.write(json.dumps({"send": 1, "raw": batches.sha(whole)}) + "\n")
    assert "sent 210 of 210" in send("sol61", api) and len(contexts_in("passed")) == 14


def test_an_error_while_asking_whose_key_it_is_prints_no_provider_text():
    class Fails(API):
        def organization(self):
            raise ConnectionError("MOCK SECRET 0.37")

    with pytest.raises(SystemExit, match="ConnectionError") as e:
        send("opus55", Fails("opus55"))
    assert "0.37" not in str(e.value) and not (paths.PRIVATE / "batches.jsonl").exists()


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_sends_nothing(limit):
    api = API("opus55")
    with pytest.raises(SystemExit, match="limit must be 1 or more"):
        send("opus55", api, limit=limit)
    assert api.sent == {}


def test_a_limit_is_kept():
    api = API("opus55")
    assert "sent 3 of 14" in send("opus55", api, limit=3)
    assert [len(x) for x in api.sent.values()] == [3]


def test_the_command_line_passes_its_arguments_through(monkeypatch):
    seen = []
    monkeypatch.setattr(batches, "send", lambda *a: seen.append(a) or "MOCK")
    monkeypatch.setattr(batches, "collect", lambda *a: seen.append(a) or ["MOCK"])
    cli.main(["send", "sol62", "--cap", "2.5", "--organization", "MOCK-org", "--limit", "4"])
    cli.main(["send", "opus56", "--cap", "90", "--organization", "MOCK-org"])
    cli.main(["collect", "sol61"])
    cli.main(["collect", "sol61", "--accept", "MOCK-batch"])
    assert seen == [("sol62", 2.5, "MOCK-org", 4), ("opus56", 90.0, "MOCK-org", None), ("sol61", None), ("sol61", "MOCK-batch")]


def test_an_empty_organization_never_matches():
    with pytest.raises(SystemExit, match="organization"):
        batches.send("opus55", 100.0, "", None, API("opus55", org=""))


def test_the_intent_to_send_is_on_disk_before_the_batch_goes_out(monkeypatch):
    synced, real, log = [], batches.os.fsync, paths.PRIVATE / "batches.jsonl"
    monkeypatch.setattr(batches.os, "fsync", lambda fd: synced.append(batches.os.fstat(fd).st_ino) or real(fd))

    class Watch(API):
        def send(self, lines):
            record = [json.loads(x) for x in log.read_text().splitlines()]
            assert record[-1]["contexts"] == [x["custom_id"] for x in lines] and log.stat().st_ino in synced
            listed = list(csv.DictReader((paths.OUTPUTS / "batches.csv").open()))
            assert [(r["send"], r["contexts"], r["batch"]) for r in listed] == [("1", "14", "")]
            synced.clear()
            return super().send(lines)

    send("opus55", Watch("opus55"))
    assert log.stat().st_ino in synced
    assert next(csv.DictReader((paths.OUTPUTS / "batches.csv").open()))["batch"] == "MOCK-opus55-1"


class Odd(API):
    """A MOCK provider whose finished batch goes through `change` until it is told to behave."""

    change = None

    def fetch(self, batch):
        got = super().fetch(batch)
        return self.change(got) if self.change else got


def dropped(got):  # a reply is missing, and the provider's count shows it
    return {"facts": {**got["facts"], "replies": got["facts"]["replies"] - 1}, "lines": got["lines"][1:]}


def unlisted(got):  # a request that failed is missing from the error file
    return {"facts": {**got["facts"], "failed": 1}, "lines": got["lines"]}


def lines(change):
    return lambda got: {**got, "lines": change(got["lines"])}


ODD = {
    "dropped": (dropped, "holds 13 replies and 0 errors, and the provider counts 14 and 0"),
    "unlisted": (unlisted, "holds 14 replies and 0 errors, and the provider counts 14 and 1"),
    "a line short": (lines(lambda x: x[1:]), "do not match the contexts sent"),
    "a line twice": (lines(lambda x: x + x[:1]), "do not match the contexts sent"),
    "a foreign line": (lines(lambda x: x[1:] + [{**x[0], "custom_id": "sol-1_sol61_grid_r1"}]), "do not match the contexts sent"),
    "an id alone": (lines(lambda x: [{"custom_id": x[0]["custom_id"]}] + x[1:]), "1 of its result lines have a form we cannot read"),
    "no line at all": (lines(lambda x: [None] + x[1:]), "1 of its result lines have a form we cannot read"),
    "broken text": (lines(lambda x: [json.dumps(x[0])[:40]] + x[1:]), "1 of its result lines have a form we cannot read"),
    "no counts": (lambda got: {**got, "facts": {**got["facts"], "made": None}}, "gives no count"),
    "counts in words": (lambda got: {**got, "facts": {**got["facts"], "made": "MOCK 0.37"}}, "gives no count"),
    "nothing": (lambda got: {}, "reading it broke off (KeyError)"),
}


def body(x):
    return x["result"]["message"] if "result" in x else x["response"]["body"]


def spoiled(**other):
    """Every result line with these fields of its reply changed."""
    return lines(lambda got: [body(x).update(other) or x for x in got])


ODD |= {
    "no model": (spoiled(model=None), "14 of its result lines have a form we cannot read"),
    "no stop reason": (spoiled(stop_reason=None, status=None), "14 of its result lines have a form we cannot read"),
    "a new stop reason": (spoiled(stop_reason="MOCK", status="incomplete", incomplete_details={"reason": "MOCK"}), "14 of its result lines have a form we cannot read"),
    "a new kind of text": (spoiled(content=[{"type": "MOCK", "text": "{}"}], output=[{"type": "MOCK", "text": "{}"}]), "14 of its result lines have a form we cannot read"),
}


@pytest.mark.parametrize("model", ["opus55", "sol61"])
@pytest.mark.parametrize("name", ODD)
def test_results_that_do_not_add_up_wait_and_cost_nothing_twice(model, name):
    """The batch stays out at its full ceiling, another batch still comes in, and a sound download is taken later."""
    change, why = ODD[name]
    api = Odd(model)
    send(model, api, limit=13)
    send(model, api)
    first = "MOCK-" + model + "-1"
    api.change = lambda got: change(got) if len(got["lines"]) == 13 else got
    why = why.replace("14", "13").replace("holds 13", "holds 12" if name == "dropped" else "holds 13")
    before = len(list((paths.PRIVATE / "raw").iterdir())) if (paths.PRIVATE / "raw").exists() else 0
    said = batches.collect(model, api=api)
    assert first in said[0] and why in said[0] and "1 passed" in said[1]
    assert {a["batch"] for a in batches.attempts()} == {f"MOCK-{model}-2"} and len(batches.waiting()) == 1
    assert send(model, api) == f"{model}: nothing to send"
    batches.collect(model, api=api)
    kept = [p for p in (paths.PRIVATE / "raw").iterdir() if p.name.startswith(f"{first}.")]
    assert before == 0 and len(kept) == (name != "nothing") and "0.37" not in "".join(said)  # one copy of the same download
    api.change = None
    assert "13 passed" in batches.collect(model, api=api)[0]
    assert "sent 210 of 210" in send(model, api)


@pytest.mark.parametrize("name", ["dropped", "a line twice", "an id alone", "a foreign line"])
def test_accepted_results_hold_what_we_cannot_read_until_a_person_gives_it_up(name):
    api = Odd("sol61")
    send("sol61", api)
    api.change = ODD[name][0]
    lost = api.sent["MOCK-sol61-1"][-1]["custom_id"]  # a MOCK batch comes back in reverse
    assert "13 passed" in batches.collect("sol61", "MOCK-sol61-1", api)[0] and contexts_in("held") == {lost}
    one = batches.ceiling(batches.contexts()[lost])
    assert batches.spent("sol61") == pytest.approx(one + 13 * (1000 * 1 + 200 * 5) / 1e6)
    assert any(x.startswith("sol61: ") and "1 held" in x for x in batches.status())
    api.change = None
    assert send("sol61", api) == "sol61: nothing to send"  # the held context stays back, and the other 210 with it
    before = batches.spent("sol61")
    with (paths.PRIVATE / "batches.jsonl").open("a") as f:
        f.write(json.dumps({"send": 1, "resend": [lost], "why": "MOCK"}) + "\n")
    assert "sent 1 of 1" in send("sol61", api)
    assert batches.spent("sol61") == before  # the lost attempt still counts at its ceiling
    assert contexts_in("lost") == {lost} and contexts_in("none") == contexts_in("held") == set()
    batches.collect("sol61", api=api)
    assert "sent 210 of 210" in send("sol61", api)
    batches.collect("sol61", api=api)
    assert batches.unclosed("sol61") == [] and contexts_in("lost") == {lost}


def test_accepting_one_batch_leaves_the_others_waiting():
    api = Odd("sol61")
    for n in (7, None):
        send("sol61", api, limit=n)
    api.change = dropped
    said = batches.collect("sol61", "MOCK-sol61-1", api)
    assert "6 passed, 1 held" in said[0] or "1 held" in said[0] and "waits" in said[1]
    assert "MOCK-sol61-2 waits" in said[1] and [b["batch"] for b in batches.waiting()] == ["MOCK-sol61-2"]
    for gone in ("MOCK-sol61-1", "MOCK"):
        with pytest.raises(SystemExit, match="no batch MOCK.* is waiting"):
            batches.collect("sol61", gone, api)


def test_every_different_download_is_kept_and_an_empty_one_can_be_accepted():
    api = Odd("sol61")
    send("sol61", api)
    for n in (1, 2, 2, 14):
        api.change = lines(lambda x, n=n: x[n:])
        assert "waits" in batches.collect("sol61", api=api)[0]
    assert len(list((paths.PRIVATE / "raw").iterdir())) == 3
    assert "14 held" in batches.collect("sol61", "MOCK-sol61-1", api)[0]
    assert batches.spent("sol61") == pytest.approx(14 * (31_000 * 1.25 + 64_000 * 5) / 1e6)


def test_a_batch_whose_download_breaks_off_waits_and_the_next_one_comes_in():
    class Breaks(API):
        bad = ("MOCK-sol61-1",)

        def fetch(self, batch):
            if batch in self.bad:
                raise ConnectionError("MOCK SECRET 0.37")
            return None if batch == "MOCK-sol61-2" and self.bad else super().fetch(batch)

    api = Breaks("sol61")
    for n in (4, 5, None):
        send("sol61", api, limit=n)
    said = batches.collect("sol61", api=api)
    assert "reading it broke off (ConnectionError)" in said[0] and "still runs" in said[1] and "5 passed" in said[2]
    assert "0.37" not in "".join(said)
    api.bad = ()
    assert len(batches.collect("sol61", api=api)) == 2 and "sent 210 of 210" in send("sol61", api)


def test_an_error_line_that_reports_tokens_is_paid_for():
    api = Odd("sol61")

    def charged(got):
        got["lines"][0]["response"] = {"status_code": 500, "body": {"error": {"code": "MOCK"}, "usage": {"input_tokens": 1000, "input_tokens_details": {"cache_write_tokens": 0}, "output_tokens": 50_000}}}
        return finished(got["lines"])

    api.change = charged
    send("sol61", api, limit=1)
    assert "1 none" in batches.collect("sol61", api=api)[0]
    assert batches.spent("sol61") == pytest.approx((1000 * 1 + 50_000 * 5) / 1e6)


def test_what_is_spent_and_what_is_out_add_up_under_the_cap():
    api = API("sol61")
    one = batches.ceiling(batches.choose("sol61")[0])
    api.tokens = (31_000, design.MAX_OUTPUT_TOKENS, 0, 0, 31_000)
    send("sol61", api, limit=6)
    batches.collect("sol61", api=api)
    send("sol61", api, limit=6)
    assert "sent 1 of 2" in send("sol61", api, 13.5 * one)


def contexts_in(state):
    return batches.contexts_of(batches.attempts(), state)


def test_a_batch_the_provider_refuses_whole_costs_nothing_and_goes_out_again():
    api = Odd("sol61")
    send("sol61", api)
    api.change = lambda got: finished([], ran=False)
    assert "14 none" in batches.collect("sol61", api=api)[0]
    assert batches.spent("sol61") == 0 and "sent 14 of 14" in send("sol61", api)


def test_a_batch_costs_what_the_provider_counts_when_its_replies_add_up_to_less():
    api = Odd("sol61")
    usage = {"input_tokens": 90_000, "input_tokens_details": {"cached_tokens": 40_000}, "output_tokens": 70_000}
    api.change = lambda got: {**got, "facts": {**got["facts"], "usage": usage}}
    send("sol61", api)
    batches.collect("sol61", api=api)
    assert batches.spent("sol61") == pytest.approx((50_000 * 1 + 40_000 * 0.05 + 70_000 * 5) / 1e6)
    assert batches.spent("sol61") > 14 * (1000 * 1 + 200 * 5) / 1e6


def test_a_batch_total_that_we_cannot_read_costs_the_most_it_could():
    api = Odd("sol61")
    api.change = lambda got: {**got, "facts": {**got["facts"], "usage": {"input_tokens": "MOCK", "total_tokens": 5}}}
    send("sol61", api)
    assert "14 passed" in batches.collect("sol61", api=api)[0]
    assert batches.spent("sol61") == pytest.approx(14 * (31_000 * 1.25 + 64_000 * 5) / 1e6)


def test_an_edited_reason_or_error_is_never_printed():
    """Every provider's field that could carry text of a model's comes out as one of our own phrases."""
    secret = "MOCK SECRET 0.37"
    for model in ("opus55", "sol61"):
        api = Odd(model)

        def spoil(got):
            for x in got["lines"]:
                if model == "opus55":
                    x["result"]["message"]["stop_reason"] = secret
                else:
                    x["response"]["body"] |= {"status": "incomplete", "incomplete_details": {"reason": secret}, "error": secret}
            return got

        api.change = spoil
        send(model, api)
        said = batches.collect(model, api=api) + batches.collect(model, f"MOCK-{model}-1", api) + batches.status()
        assert "waits" in said[0] and "14 held" in said[1]
        assert secret not in "".join(said) + (paths.OUTPUTS / "attempts.csv").read_text()


@pytest.mark.parametrize(
    "usage",
    [
        None,
        {"input_tokens": 1000, "output_tokens": None},
        {"input_tokens": 1000, "output_tokens": -5},
        {"input_tokens": 1000, "output_tokens": 200.5},
        {"input_tokens": 1000, "output_tokens": 200, "input_tokens_details": {"cached_tokens": 9000, "cache_write_tokens": 0}},
        {"input_tokens": 1000, "output_tokens": 200, "output_tokens_details": {"reasoning_tokens": 300}},
    ],
)
def test_a_reply_without_sound_token_counts_costs_the_most_it_could(usage):
    api = Odd("sol61")

    def spoil(got):
        got["lines"][0]["response"]["body"]["usage"] = usage
        return got

    api.change = spoil
    send("sol61", api, limit=2)
    batches.collect("sol61", api=api)
    assert [a["state"] for a in batches.attempts()] == ["passed"] * 2
    assert sorted(a["output_tokens"] for a in batches.attempts()) == ["", "200"]
    assert batches.spent("sol61") == pytest.approx((31_000 * 1.25 + 64_000 * 5) / 1e6 + (1000 * 1 + 200 * 5) / 1e6)
    assert any("1,000 in, 200 out" in x for x in batches.status())


def test_a_failed_reply_costs_as_much_as_a_passed_one():
    for model, script in (("opus55", None), ("opus56", lambda c: ("answer", "MOCK"))):
        api = API(model, script)
        send(model, api)
        batches.collect(model, api=api)
    assert batches.spent("opus55") == batches.spent("opus56") == pytest.approx(14 * (1000 * 2 + 200 * 10) / 1e6)


def test_every_file_is_on_disk_before_it_replaces_the_old_one(monkeypatch):
    synced, real = [], batches.os.fsync
    monkeypatch.setattr(batches.os, "fsync", lambda fd: synced.append(batches.os.fstat(fd).st_ino) or real(fd))
    batches._write(paths.OUTPUTS / "MOCK", "MOCK")
    assert (paths.OUTPUTS / "MOCK").stat().st_ino in synced


@pytest.mark.parametrize("model", design.MODELS)
@pytest.mark.parametrize("text", ["", " \n"])
def test_a_finished_reply_with_no_text_is_a_failed_answer(model, text):
    context = next(c for c in batches.contexts().values() if c["model"] == model)
    line = reply(model, context["context"], text)
    for content in (None, []):
        if content is not None:  # only reasoning, no message
            where = line["result"]["message"]["content"] if "result" in line else line["response"]["body"]["output"]
            del where[1]
        record = providers.READ[design.MODELS[model]["provider"]](line)
        assert batches.grade(record, context)[0]["state"] == "failed"


def test_a_changed_prompt_stops_the_send():
    c = batches.choose("sol61")[0]
    (paths.PRIVATE / "prompts" / f"{c['prompt']}.md").write_text("MOCK changed")
    with pytest.raises(SystemExit, match="differs from design/prompts.csv"):
        send("sol61", API("sol61"))


def test_a_broken_send_stops_every_later_one():
    class Broken(API):
        def send(self, lines):
            raise ConnectionError("MOCK SECRET")

    with pytest.raises(SystemExit, match="broke off .ConnectionError") as e:
        send("opus55", Broken("opus55"))
    assert "SECRET" not in str(e.value)
    for model in design.MODELS:
        with pytest.raises(SystemExit, match="broke off"):
            send(model, API(model))
    assert batches.collect("opus55", api=API("opus55")) == []
    with (paths.PRIVATE / "batches.jsonl").open("a") as f:  # a person finds that no batch was made
        f.write(json.dumps({"send": 1, "batch": batches.NO_BATCH}) + "\n")
    assert "sent 14 of 14" in send("opus55", API("opus55"))
    assert [b["send"] for b in batches.sent()] == [2]


def test_the_notes_need_the_registered_design(monkeypatch):
    def refuse():
        raise SystemExit("MOCK not registered")

    monkeypatch.setattr(registration, "check", refuse)
    with pytest.raises(SystemExit, match="MOCK not registered"):
        batches.notes()


def test_a_running_batch_waits_and_collecting_twice_changes_nothing():
    api = API("sol61")
    send("sol61", api)
    api.ended = False
    assert "still runs" in batches.collect("sol61", api=api)[0]
    assert batches.attempts() == []
    api.ended = True
    batches.collect("sol61", api=api)
    before = [(paths.OUTPUTS / n).read_bytes() for n in ("attempts.csv", "answers.csv")]
    assert batches.collect("sol61", api=api) == []
    batches.rebuild()
    assert before == [(paths.OUTPUTS / n).read_bytes() for n in ("attempts.csv", "answers.csv")]


@pytest.mark.parametrize("model", design.MODELS)
def test_grading(model):
    context = next(c for c in batches.contexts().values() if c["model"] == model and c["cell"] == "dem_49.5")
    good = fenced(answer(("dem_49.5",), p=0.3))
    read = lambda **k: batches.grade(providers.READ[design.MODELS[model]["provider"]](reply(model, context["context"], good, **k)), context)  # noqa: E731
    attempt, rows = read()
    assert attempt["state"] == "passed" and {r["cell"] for r in rows} == {"dem_49.5"}
    assert {r["question"]: float(r["value"]) for r in rows}["ercot_pause_lifted"] == pytest.approx(30)
    assert [attempt[f"{k}_tokens"] for k in providers.TOKENS] == [1000, 200, 50, 0, 0]
    assert read(served=design.MODELS[model]["id"] + "-2026-09-01")[0]["state"] == "passed"
    for other in ("MOCK", design.MODELS[model]["id"] + "-healthcare", "x" + design.MODELS[model]["id"]):
        attempt, rows = read(served=other)
        assert attempt["state"] == "failed" and rows == [] and attempt["problem"] == "another model served the reply"
    attempt, rows = read(state="cut")
    assert attempt["state"] == "failed" and rows == [] and "stopped early" in attempt["problem"]
    assert read(state="none")[0]["state"] == "none"


@pytest.mark.parametrize("model, name", [("opus55", "claude-opus-5-5"), ("sol61", "gpt-6.1-sol"), ("opus56", "claude-opus-5-6"), ("sol62", "gpt-6.2-sol")])
def test_each_model_has_its_own_id(model, name):
    assert design.MODELS[model]["id"] == name
    assert [m for m in design.MODELS if batches.served_by(name, m)] == [model]
    for end, want in (("-2026-12-31", True), ("-20261231", True), ("-2027-02-29", False), ("-00000000", False), ("-2026-1231", False), ("-", False), ("-mini", False)):
        assert batches.served_by(name + end, model) is want


def test_problems_never_quote_the_model():
    context = batches.contexts()["opus-1_opus55_grid_r1"]
    text = fenced(answer(p="MOCK SECRET")) + "MOCK SECRET"
    attempt, _ = batches.grade(providers.read_anthropic(reply("opus55", context["context"], text)), context)
    assert attempt["state"] == "failed" and "SECRET" not in json.dumps(attempt)


def test_a_refusal_fails_even_when_it_holds_a_whole_answer():
    context = batches.contexts()["opus-1_opus55_grid_r1"]
    line = reply("opus55", context["context"], fenced(answer()))
    line["result"]["message"]["stop_reason"] = "refusal"
    assert batches.grade(providers.read_anthropic(line), context)[0]["state"] == "failed"


def test_an_expired_openai_request_is_no_reply():
    line = {"id": "MOCK", "custom_id": "MOCK", "response": None, "error": {"code": "batch_expired", "message": "MOCK"}}
    assert providers.read_openai(line)["state"] == "none"


def test_openai_commentary_is_not_the_answer():
    line = reply("sol61", "MOCK", fenced(answer(p=0.7)))
    final = line["response"]["body"]["output"][1]
    draft = {"type": "message", "phase": "commentary", "content": [{"type": "output_text", "text": fenced(answer(p=0.2))}]}
    for phase in ("final_answer", None):
        line["response"]["body"]["output"] = [draft, {**final, "phase": phase}, draft]
        assert providers.read_openai(line)["text"] == final["content"][0]["text"]


def test_an_openai_refusal_is_a_failed_answer():
    line = reply("sol61", "MOCK", "")
    line["response"]["body"]["output"][1]["content"] = [{"type": "refusal", "refusal": "MOCK"}]
    assert providers.read_openai(line)["state"] == "cut"


def test_status_prints_counts_and_no_forecast():
    api = API("opus55", lambda c: ("answer", fenced(answer(keys_of(c), p=0.123456))))
    send("opus55", api)
    said = batches.collect("opus55", api=api) + batches.status()
    assert "14 passed" in said[0] and "14 of 224 passed" in said[1]
    assert not any("123456" in s or "12.3456" in s for s in said)
    assert len(KEYS) == 6

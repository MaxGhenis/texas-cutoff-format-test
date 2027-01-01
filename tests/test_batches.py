"""Sending, collecting and grading, against a MOCK provider."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from mock import API, answer, fenced, keys_of, reply

from cutoff import batches, design, paths, providers, registration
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
        batches.collect(model, api)
        assert "sent 210 of 210 open contexts" in send(model, api)
        batches.collect(model, api)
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
    batches.collect(model, api)
    for _ in range(2):  # the lost context holds the rest back until it comes back
        assert [c["context"] for c in batches.choose(model)] == [lost]
        send(model, api)
        batches.collect(model, api)
    api.script = lambda c: ("answer", "MOCK") if c == bad else ("answer", fenced(answer(keys_of(c))))
    while batches.choose(model):
        send(model, api)
        batches.collect(model, api)
    mine = [a for a in batches.attempts() if a["context"] == bad]
    assert [a["state"] for a in mine] == ["failed"] * 3 and {a["problem"] for a in mine} == {"no JSON object"}
    assert [a["state"] for a in batches.attempts() if a["context"] == lost] == ["none"] * 3 + ["passed"]
    assert batches.open_contexts(model) == []


def test_the_rest_stays_back_when_too_few_first_answers_pass():
    first = [c["context"] for c in batches.choose("sol61")]
    api = API("sol61", lambda c: ("answer", "MOCK") if c in first[:3] else ("answer", fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api)
    with pytest.raises(SystemExit, match="11 of 14"):
        send("sol61", api)


def test_twelve_first_answers_are_enough():
    first = batches.choose("sol61")
    grid, alone = ([c["context"] for c in first if c["arm"] == arm] for arm in ("grid", "alone"))
    bad = {grid[0], alone[0]}
    api = API("sol61", lambda c: ("answer", "MOCK") if c in bad else ("answer", fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api)
    assert "sent 212 of 212" in send("sol61", api)


def test_eleven_first_answers_are_too_few():
    first = batches.choose("sol61")
    bad = [c["context"] for c in first if c["arm"] == "alone"][:3]
    api = API("sol61", lambda c: ("answer", "MOCK" if c in bad else fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api)
    with pytest.raises(SystemExit, match="11 of 14 first answers passed, 2 of 2 in the grid"):
        send("sol61", api)


def test_a_model_with_no_grid_answer_goes_no_further():
    api = API("sol61", lambda c: ("answer", "MOCK" if "_grid_" in c else fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api)
    with pytest.raises(SystemExit, match="12 of 14 first answers passed, 0 of 2 in the grid"):
        send("sol61", api)


@pytest.mark.parametrize("said, want", [(None, ""), ("none", ""), (" None. ", ""), ("N/A", ""), ("MOCK: I know a count", "MOCK: I know a count"), (["MOCK"], '["MOCK"]')])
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
    limit = (31_000, design.MAX_OUTPUT_TOKENS, 0)  # 30,000 bytes is at most 30,000 tokens, and 1,000 frame them
    api = {m: API(m) for m in design.MODELS}
    for a in api.values():
        a.tokens = limit
    one = batches.ceiling(next(c for c in batches.contexts().values() if c["model"] == "sol61"))
    assert one == pytest.approx(providers.cost("sol61", *limit[:2]))
    cap = 20.5 * one
    assert "sent 14 of 14" in send("sol61", api["sol61"], cap)
    assert "sent 6 of 14" in send("sol62", api["sol62"], cap)  # sol61's batch is still out
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", api["sol62"], cap)
    for m in ("sol61", "sol62"):
        batches.collect(m, api[m])
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", api["sol62"], cap)
    assert 19 * one < batches.spent("sol61") + batches.spent("sol62") <= cap
    assert "sent 14 of 14" in send("opus55", api["opus55"], 15 * batches.ceiling(batches.choose("opus55")[0]))


def test_cheap_replies_free_room_under_the_cap():
    api = API("sol61")
    cap = 14.5 * batches.ceiling(batches.choose("sol61")[0])
    send("sol61", api, cap)
    batches.collect("sol61", api)
    assert "sent 14 of 210" in send("sol61", api, cap)


def test_two_sends_at_once_cannot_both_go_out():
    class Second(API):
        """Another send starts while this one is talking to the provider."""

        def send(self, lines):
            for act in (lambda: send("opus55", other), lambda: batches.collect("opus55", other)):
                with pytest.raises(SystemExit, match="another send or collect"):
                    act()
            return super().send(lines)

    other, api = API("opus55"), Second("opus55")
    send("opus55", api)
    assert other.sent == {} and len(batches.sent()) == 1


@pytest.mark.parametrize("broken", ["before the tables", "between the tables"])
def test_a_crash_while_collecting_pays_for_nothing_twice(monkeypatch, broken):
    api = API("sol61")
    send("sol61", api)
    write, calls = batches._write, []

    def crash(path, text):
        calls.append(path.name)
        if len(calls) > (3 if broken == "before the tables" else 4):  # two tables on entry, then the raw lines
            raise KeyboardInterrupt
        write(path, text)

    monkeypatch.setattr(batches, "_write", crash)
    with pytest.raises(KeyboardInterrupt):
        batches.collect("sol61", api)
    monkeypatch.setattr(batches, "_write", write)
    assert list((paths.PRIVATE / "raw").iterdir())
    assert "sent 210 of 210" in send("sol61", api)
    assert sum(a["state"] == "passed" for a in batches.attempts()) == 14
    sent = [x["custom_id"] for lines in api.sent.values() for x in lines]
    assert len(sent) == len(set(sent)) == 224


def test_a_copy_without_the_private_store_keeps_its_tables_and_sends_nothing():
    api = API("sol61")
    send("sol61", api)
    batches.collect("sol61", api)
    before = (paths.OUTPUTS / "attempts.csv").read_bytes()
    (paths.PRIVATE / "batches.jsonl").unlink()
    with pytest.raises(SystemExit, match="not the study's own store"):
        send("sol61", api)
    assert (paths.OUTPUTS / "attempts.csv").read_bytes() == before


def test_a_record_that_names_a_send_twice_stops_everything():
    send("opus55", API("opus55"))
    log = paths.PRIVATE / "batches.jsonl"
    log.write_text(log.read_text() * 2)
    with pytest.raises(SystemExit, match="names a send twice"):
        send("sol61", API("sol61"))


def test_a_changed_prompt_stops_the_send():
    c = batches.choose("sol61")[0]
    (paths.PRIVATE / "prompts" / f"{c['prompt']}.md").write_text("MOCK changed")
    with pytest.raises(SystemExit, match="differs from design/prompts.csv"):
        send("sol61", API("sol61"))


def test_a_broken_send_stops_every_later_one():
    class Broken(API):
        def send(self, lines):
            raise ConnectionError("MOCK")

    with pytest.raises(ConnectionError):
        send("opus55", Broken("opus55"))
    for model in design.MODELS:
        with pytest.raises(SystemExit, match="broke off"):
            send(model, API(model))
    assert batches.collect("opus55", API("opus55")) == []
    with (paths.PRIVATE / "batches.jsonl").open("a") as f:  # a person finds that no batch was made
        f.write(json.dumps({"send": 1, "batch": batches.NO_BATCH}) + "\n")
    assert "sent 14 of 14" in send("opus55", API("opus55"))
    assert [b["send"] for b in batches.sent()] == [2]


@pytest.mark.parametrize("extra", ["sol-1_sol61_grid_r1", "MOCK"])
def test_a_result_for_a_context_that_was_not_sent_stops_the_collection(extra):
    class Extra(API):
        def fetch(self, batch):
            return super().fetch(batch)[1:] + [reply(self.model, extra, "MOCK")]

    api = Extra("sol61")
    send("sol61", api)
    with pytest.raises(SystemExit, match="do not match the contexts sent"):
        batches.collect("sol61", api)


def test_a_running_batch_waits_and_collecting_twice_changes_nothing():
    api = API("sol61")
    send("sol61", api)
    api.ended = False
    assert "still runs" in batches.collect("sol61", api)[0]
    assert batches.attempts() == []
    api.ended = True
    batches.collect("sol61", api)
    before = [(paths.OUTPUTS / n).read_bytes() for n in ("attempts.csv", "answers.csv")]
    assert batches.collect("sol61", api) == []
    batches.rebuild()
    assert before == [(paths.OUTPUTS / n).read_bytes() for n in ("attempts.csv", "answers.csv")]


def test_a_context_the_provider_leaves_out_counts_as_no_reply():
    api = API("sol61", lambda c: ("no line", ""))
    send("sol61", api)
    batches.collect("sol61", api)
    assert {a["state"] for a in batches.attempts()} == {"none"}
    assert len(batches.open_contexts("sol61")) == 224


@pytest.mark.parametrize("model", design.MODELS)
def test_grading(model):
    context = next(c for c in batches.contexts().values() if c["model"] == model and c["cell"] == "dem_49.5")
    good = fenced(answer(("dem_49.5",), p=0.3))
    read = lambda **k: batches.grade(providers.READ[design.MODELS[model]["provider"]](reply(model, context["context"], good, **k)), context)  # noqa: E731
    attempt, rows = read()
    assert attempt["state"] == "passed" and {r["cell"] for r in rows} == {"dem_49.5"}
    assert {r["question"]: float(r["value"]) for r in rows}["ercot_pause_lifted"] == pytest.approx(30)
    assert (attempt["input_tokens"], attempt["output_tokens"], attempt["reasoning_tokens"]) == (1000, 200, 50)
    assert read(served=design.MODELS[model]["id"] + "-2026-09-01")[0]["state"] == "passed"
    for other in ("MOCK", design.MODELS[model]["id"] + "-healthcare", "x" + design.MODELS[model]["id"]):
        attempt, rows = read(served=other)
        assert attempt["state"] == "failed" and rows == [] and attempt["problem"] == "another model served the reply"
    attempt, rows = read(state="cut")
    assert attempt["state"] == "failed" and rows == [] and "stopped early" in attempt["problem"]
    assert read(state="none")[0]["state"] == "none"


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
    said = batches.collect("opus55", api) + batches.status()
    assert "14 passed" in said[0] and "14 of 224 passed" in said[1]
    assert not any("123456" in s or "12.3456" in s for s in said)
    assert len(KEYS) == 6

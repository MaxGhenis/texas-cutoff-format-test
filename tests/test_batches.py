"""Sending, collecting and grading, against a MOCK provider."""

from __future__ import annotations

import csv
import hashlib
import json

import pytest
from mock import API, answer, fenced, keys_of, reply

from cutoff import batches, design, paths, providers
from cutoff.jump import KEYS


@pytest.fixture(autouse=True)
def study(tmp_path, monkeypatch):
    """MOCK prompts with their own table, and a MOCK registration."""
    real = paths.DESIGN
    monkeypatch.setattr(paths, "DESIGN", tmp_path / "design")
    paths.DESIGN.mkdir()
    (paths.DESIGN / "contexts.csv").write_bytes((real / "contexts.csv").read_bytes())
    (paths.PRIVATE / "prompts").mkdir(parents=True)
    with (paths.DESIGN / "prompts.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "chars", "sha256"])
        for p in sorted({c["prompt"] for c in batches.contexts().values()}):
            text = f"MOCK prompt {p}"
            (paths.PRIVATE / "prompts" / f"{p}.md").write_text(text)
            w.writerow([p, 30_000, hashlib.sha256(text.encode()).hexdigest()])
    paths.PREREG.mkdir(parents=True)
    line = hashlib.sha256((paths.ROOT / "pyproject.toml").read_bytes()).hexdigest() + "  pyproject.toml\n"
    (paths.PREREG / "SHA256SUMS").write_text(line)
    (paths.PREREG / "SHA256SUMS.ots").write_text("MOCK")


def send(model, api, cap=1000.0, limit=None):
    return batches.send(model, cap, "MOCK-org", limit, api)


def test_a_run_goes_first_batch_then_rest_then_closes():
    for model in design.MODELS:
        api = API(model)
        assert "sent 14 contexts" in send(model, api)
        assert send(model, api) == f"{model}: nothing to send"  # the rest waits for the first batch
        batches.collect(model, api)
        assert "sent 210 contexts" in send(model, api)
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
    for _ in range(3):  # the lost context holds the rest back until it comes back
        assert [c["context"] for c in batches.choose(model)] == [lost]
        send(model, api)
        batches.collect(model, api)
    api.script = lambda c: ("answer", "MOCK") if c == bad else ("answer", fenced(answer(keys_of(c))))
    while batches.choose(model):
        send(model, api)
        batches.collect(model, api)
    mine = [a for a in batches.attempts() if a["context"] == bad]
    assert [a["state"] for a in mine] == ["failed"] * 3 and {a["problem"] for a in mine} == {"no JSON object"}
    assert [a["state"] for a in batches.attempts() if a["context"] == lost] == ["none"] * 4 + ["passed"]
    assert batches.open_contexts(model) == []


def test_the_rest_stays_back_when_too_few_first_answers_pass():
    first = [c["context"] for c in batches.choose("sol61")]
    api = API("sol61", lambda c: ("answer", "MOCK") if c in first[:3] else ("answer", fenced(answer(keys_of(c)))))
    send("sol61", api)
    batches.collect("sol61", api)
    with pytest.raises(SystemExit, match="11 of 14"):
        send("sol61", api)


def test_nothing_goes_out_past_the_cap_or_on_another_organizations_key():
    api = API("opus55", org="MOCK-other")
    with pytest.raises(SystemExit, match="cap"):
        send("opus55", api, cap=1.0)
    with pytest.raises(SystemExit, match="organization"):
        send("opus55", api)
    assert api.sent == {} and batches.sent() == []


def test_the_cap_counts_money_spent_and_batches_still_out():
    api = API("opus55")
    send("opus55", api, limit=7)
    one = batches.estimate("opus55", [batches.contexts()[c] for c in batches.sent()[0]["contexts"]])
    with pytest.raises(SystemExit, match="cap"):
        send("opus55", api, cap=one * 1.5)
    batches.collect("opus55", api)
    assert batches.spent("opus55") == pytest.approx(7 * (1000 * 2 + 200 * 10) / 1e6)


def test_the_cap_covers_every_model_of_a_provider():
    first, second = API("sol61"), API("sol62")
    send("sol61", first)
    each = batches.estimate("sol62", batches.choose("sol62"))
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", second, cap=1.5 * each)  # sol61's batch is still out
    batches.collect("sol61", first)
    left = batches.spent("sol61")
    with pytest.raises(SystemExit, match="openai.*cap"):
        send("sol62", second, cap=each + left / 2)
    send("opus55", API("opus55"), cap=3 * each)  # the other provider has its own cap
    assert "sent 14" in send("sol62", second, cap=each + 2 * left)


def test_nothing_goes_out_unregistered_or_after_a_registered_file_changes():
    api = API("opus55")
    (paths.PREREG / "SHA256SUMS").write_text("0" * 64 + "  pyproject.toml\n")
    with pytest.raises(SystemExit, match="differs from the registered"):
        send("opus55", api)
    (paths.PREREG / "SHA256SUMS.ots").unlink()
    with pytest.raises(SystemExit, match="not registered"):
        send("opus55", api)
    assert api.sent == {}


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

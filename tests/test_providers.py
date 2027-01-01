"""The real adapters, over MOCK clients shaped like the two SDKs. Nothing here reaches a provider."""

from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest
from mock import fenced, reply

from cutoff import design, providers

# conftest.py replaces both classes while a test runs, so that no test can reach a provider. These tests keep the
# real ones and give each a MOCK client.
ANTHROPIC, OPENAI = providers.Anthropic, providers.OpenAI


class Client:
    """A MOCK SDK client that records each paid call and the retries it allowed."""

    def __init__(self, batch=None, results=(), files=None):
        self.calls, self.retries = [], "the SDK's default"
        create = lambda **k: self.calls.append(("batch", self.retries, k)) or NS(id="MOCK-batch")  # noqa: E731
        api = NS(create=create, retrieve=lambda i: batch, results=lambda i: [NS(model_dump=lambda mode, x=x: x) for x in results])
        self.messages, self.batches = NS(batches=api), api
        self.files = NS(create=self._upload, content=lambda i: NS(text=files[i]))

    def _upload(self, file, purpose):
        self.calls.append(("file", purpose, file[1].read().decode()))
        return NS(id="MOCK-file")

    def with_options(self, max_retries):
        self.retries = max_retries
        return self


def adapter(kind, client):
    out = kind.__new__(kind)  # skips __init__, which needs a key
    out.client = client
    return out


LINES = [{"custom_id": "MOCK-1", "text": "a\u2028b"}, {"custom_id": "MOCK-2"}]


def test_anthropic_sends_once_with_no_retry():
    c = Client()
    assert adapter(ANTHROPIC, c).send(LINES) == "MOCK-batch"
    assert c.calls == [("batch", 0, {"requests": LINES})]


def test_openai_uploads_a_batch_file_and_sends_once_with_no_retry():
    c = Client()
    assert adapter(OPENAI, c).send(LINES) == "MOCK-batch"
    (_, purpose, text), batch = c.calls
    assert purpose == "batch" and [json.loads(x) for x in text.split("\n") if x] == LINES
    assert batch == ("batch", 0, {"input_file_id": "MOCK-file", "endpoint": "/v1/responses", "completion_window": "24h"})


def test_anthropic_collects_an_ended_batch_whole():
    results = [reply("opus55", "MOCK-1", "MOCK"), reply("opus55", "MOCK-2", "", "none")]
    fetch = lambda status, succeeded: adapter(ANTHROPIC, Client(NS(processing_status=status, request_counts=NS(succeeded=succeeded)), results)).fetch("MOCK")  # noqa: E731
    assert fetch("in_progress", 1) is None and fetch("canceling", 1) is None
    assert fetch("ended", 1) == results
    with pytest.raises(providers.Incomplete, match="holds 1 replies and the provider says it made 2"):
        fetch("ended", 2)


@pytest.mark.parametrize("status", ["validating", "in_progress", "finalizing", "cancelling"])
def test_openai_waits_for_a_running_batch(status):
    assert adapter(OPENAI, Client(NS(status=status))).fetch("MOCK") is None


@pytest.mark.parametrize("status", ["completed", "expired", "cancelled"])
def test_openai_collects_replies_and_errors_from_a_batch_that_has_stopped(status):
    good = {**reply("sol61", "MOCK-1", "MOCK"), "note": "a\u2028b\x85c"}
    bad = {"custom_id": "MOCK-2", "response": None, "error": {"code": "batch_expired", "message": "MOCK"}}
    files = {"out": json.dumps(good, ensure_ascii=False) + "\n", "err": json.dumps(bad) + "\n"}

    def fetch(made, out="out", err="err"):
        batch = NS(status=status, errors=None, output_file_id=out, error_file_id=err, request_counts=NS(completed=made))
        return adapter(OPENAI, Client(batch, files=files)).fetch("MOCK")

    assert fetch(1) == [good, bad] and fetch(1, err=None) == [good] and fetch(0, out=None) == [bad]
    for made, out in ((2, "out"), (1, None)):
        with pytest.raises(providers.Incomplete):
            fetch(made, out)


def test_a_batch_that_fails_its_check_says_why(capsys):
    batch = NS(status="failed", errors=NS(data=[NS(code="MOCK_code")]), output_file_id=None, error_file_id=None, request_counts=NS(completed=0))
    assert adapter(OPENAI, Client(batch)).fetch("MOCK") == []
    assert "MOCK_code" in capsys.readouterr().out


@pytest.mark.parametrize("kind", ["errored", "expired", "canceled"])
def test_anthropic_requests_that_never_ran_are_no_reply_and_free(kind):
    got = providers.read_anthropic({"custom_id": "MOCK", "result": {"type": kind}})
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [0] * 5


def test_a_failed_openai_response_keeps_the_tokens_it_reports():
    line = reply("sol61", "MOCK", "", tokens=(900, 80, 70, 0, 900))
    line["response"]["body"]["status"] = "failed"
    got = providers.read_openai(line)
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [900, 80, 70, 0, 900]


@pytest.mark.parametrize("model", design.MODELS)
def test_tokens_and_their_price(model):
    """Dollars per million, typed in from the two price pages on 2027-01-01 and not read from design.py."""
    fresh, cached, written, made = (2, 2, 2, 10) if model.startswith("opus") else (1, 0.05, 1.25, 5)
    got = providers.READ[design.MODELS[model]["provider"]](reply(model, "MOCK", fenced({}), tokens=(100_000, 200, 150, 90_000, 4_000)))
    assert [got[k] for k in providers.TOKENS] == [100_000, 200, 150, 90_000, 4_000]
    paid = providers.cost(model, got["input"], got["output"], got["cached"], got["written"])
    assert paid == pytest.approx((6_000 * fresh + 90_000 * cached + 4_000 * written + 200 * made) / 1e6)

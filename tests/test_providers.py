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


def jsonl(lines) -> str:
    return "".join((x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)) + "\n" for x in lines)


class Client:
    """A MOCK SDK client that records each paid call and the retries it allowed."""

    def __init__(self, batch=None, results=(), files=None):
        self.calls, self.retries = [], "the SDK's default"
        create = lambda **k: self.calls.append(("batch", self.retries, k)) or NS(id="MOCK-batch")  # noqa: E731
        api = NS(create=create, retrieve=lambda i: batch, results=lambda i: NS(http_response=NS(read=lambda: jsonl(results).encode())))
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


def test_anthropic_returns_an_ended_batch_with_the_providers_own_counts():
    results = [reply("opus55", "MOCK-1", "MOCK"), reply("opus55", "MOCK-2", "", "none")]
    counts = NS(succeeded=2, errored=3, expired=4, canceled=5)
    fetch = lambda status: adapter(ANTHROPIC, Client(NS(processing_status=status, request_counts=counts), results)).fetch("MOCK")  # noqa: E731
    assert fetch("in_progress") is None and fetch("canceling") is None
    assert fetch("ended") == {"lines": results, "facts": {"ran": True, "made": 2, "replies": 1, "failed": 12, "errors": 1, "usage": None}}


def test_each_adapter_reads_its_own_organization_header():
    for kind, header in ((ANTHROPIC, "anthropic-organization-id"), (OPENAI, "openai-organization")):
        for headers, want in (({header: "MOCK-org", "MOCK": "other"}, "MOCK-org"), ({"organization": "MOCK"}, "")):
            models = NS(with_raw_response=NS(list=lambda headers=headers, **k: NS(headers=headers)))
            assert adapter(kind, NS(models=models)).organization() == want


def test_openai_keeps_a_line_it_cannot_take_at_its_word_as_text():
    """Cut short, no object, or among the replies with no reply in it: each stays text, which nobody can read."""
    good, denied = reply("sol61", "MOCK-1", "MOCK"), {"custom_id": "MOCK-2", "response": None, "error": {"code": "MOCK"}}
    odd = [json.dumps(good)[:50], "[]", json.dumps(denied)]
    files = {"out": "\n".join([json.dumps(good), *odd]), "err": json.dumps(denied)}
    batch = NS(status="completed", errors=None, output_file_id="out", error_file_id="err", request_counts=None, usage=None)
    got = adapter(OPENAI, Client(batch, files=files)).fetch("MOCK")
    assert got["lines"] == [good, *odd, denied]
    assert got["facts"] == {"ran": True, "made": None, "replies": 4, "failed": None, "errors": 1, "usage": None}
    for x in odd:
        with pytest.raises(providers.UNREADABLE):
            providers.read_openai(x)


@pytest.mark.parametrize("counts", [None, NS(succeeded=1, errored=None, expired=0, canceled=0)])
def test_anthropic_counts_that_are_missing_come_back_as_none(counts):
    line = reply("opus55", "MOCK-1", "MOCK")
    got = adapter(ANTHROPIC, Client(NS(processing_status="ended", request_counts=counts), [line])).fetch("MOCK")
    assert got["lines"] == [line] and got["facts"]["failed"] is None


def test_an_anthropic_line_of_an_unknown_form_still_comes_back():
    counts = NS(succeeded=1, errored=0, expired=0, canceled=0)
    odd = [{"custom_id": "MOCK"}, {"custom_id": "MOCK", "result": "MOCK"}, '{"custom_id": "MOCK', "[]"]
    got = adapter(ANTHROPIC, Client(NS(processing_status="ended", request_counts=counts), odd)).fetch("MOCK")
    assert got["lines"] == odd and got["facts"]["replies"] == 0


@pytest.mark.parametrize("model", ["opus55", "sol61"])
def test_a_download_cut_short_comes_back_through_the_real_sdk(model):
    """The installed SDK over a MOCK network: one whole reply, then one that breaks off inside a character."""
    provider = design.MODELS[model]["provider"]
    sdk = pytest.importorskip(provider)
    web = pytest.importorskip(next(m.__name__.split(".")[0] for m in (sdk._base_client.httpx2,)) if hasattr(sdk._base_client, "httpx2") else "httpx")
    good = {**reply(model, "MOCK-1", "MOCK \u2028 \x85 é"), "note": "é"}
    cut = json.dumps(reply(model, "MOCK-2", "é"), ensure_ascii=False).encode()
    data = json.dumps(good, ensure_ascii=False).encode() + b"\n" + cut[: cut.index("é".encode()) + 1]
    url = "https://api.anthropic.com/v1/messages/batches/MOCK/results"
    batch = {"id": "MOCK", "status": "completed", "output_file_id": "MOCK-file", "request_counts": {"completed": 2, "failed": 0, "total": 2}}
    if provider == "anthropic":
        batch = {"id": "MOCK", "processing_status": "ended", "results_url": url, "request_counts": {"succeeded": 2, "errored": 0, "expired": 0, "canceled": 0, "processing": 0}}

    def network(request):
        file = request.url.path.endswith(("/results", "/content"))
        return web.Response(200, content=data) if file else web.Response(200, json=batch)

    client = {"anthropic": "Anthropic", "openai": "OpenAI"}[provider]
    client = getattr(sdk, client)(api_key="MOCK", http_client=web.Client(transport=web.MockTransport(network)))
    got = adapter({"anthropic": ANTHROPIC, "openai": OPENAI}[provider], client).fetch("MOCK")
    assert got["lines"][0] == good and len(got["lines"]) == 2 and isinstance(got["lines"][1], str)
    assert got["facts"]["made"] == 2 and providers.READ[provider](got["lines"][0])["text"] == "MOCK \u2028 \x85 é"


@pytest.mark.parametrize("status", ["validating", "in_progress", "finalizing", "cancelling"])
def test_openai_waits_for_a_running_batch(status):
    assert adapter(OPENAI, Client(NS(status=status))).fetch("MOCK") is None


@pytest.mark.parametrize("status", ["completed", "expired", "cancelled"])
def test_openai_returns_replies_and_errors_from_a_batch_that_has_stopped(status):
    good = {**reply("sol61", "MOCK-1", "MOCK"), "note": "a\u2028b\x85c"}
    bad = {"custom_id": "MOCK-2", "response": None, "error": {"code": "batch_expired", "message": "MOCK"}}
    files = {"out": json.dumps(good, ensure_ascii=False) + "\n", "err": json.dumps(bad) + "\n"}
    usage = {"input_tokens": 7, "output_tokens": 8}

    def fetch(out="out", err="err", usage=None):
        batch = NS(status=status, errors=None, output_file_id=out, error_file_id=err, request_counts=NS(completed=3, failed=4), usage=usage)
        return adapter(OPENAI, Client(batch, files=files)).fetch("MOCK")

    facts = {"ran": True, "made": 3, "replies": 1, "failed": 4, "errors": 1, "usage": None}
    assert fetch() == {"facts": facts, "lines": [good, bad]}
    assert fetch(err=None) == {"facts": facts | {"errors": 0}, "lines": [good]}
    assert fetch(out=None) == {"facts": facts | {"replies": 0}, "lines": [bad]}
    assert fetch(usage=NS(model_dump=lambda **k: usage))["facts"]["usage"] == usage


@pytest.mark.parametrize("code, want", [("MOCK_code", "MOCK_code"), ("MOCK text 0.37", "an error of an unknown form"), (None, "None")])
def test_a_batch_that_openai_refuses_says_why_and_never_ran(capsys, code, want):
    batch = NS(status="failed", errors=NS(data=[NS(code=code)]), output_file_id=None, error_file_id=None, request_counts=NS(completed=0, failed=0), usage=None)
    got = adapter(OPENAI, Client(batch)).fetch("MOCK")
    assert got["lines"] == [] and got["facts"]["ran"] is False and capsys.readouterr().out == f"MOCK: {want}\n"


OK = {"status_code": 200, "body": {"status": "completed"}}


@pytest.mark.parametrize(
    "line",
    [
        {},
        {"error": None, "response": None},
        {"error": "MOCK", "response": None},
        {"error": {}, "response": None},
        {"response": {}},
        {"response": {"body": {"status": "completed"}}},
        {"response": {**OK, "status_code": None}},
        {"response": {**OK, "status_code": 302}},
        {"response": {**OK, "body": {"status": "queued"}}},
        {"response": {**OK, "body": {}}},
        {"response": OK},
        {"response": {**reply("sol61", "MOCK", "MOCK")["response"], "status_code": 500}},
    ],
)
def test_an_openai_line_that_says_nothing_clear_is_an_error_and_never_a_free_attempt(line):
    with pytest.raises(providers.UNREADABLE):
        providers.read_openai({"custom_id": "MOCK", **line})


@pytest.mark.parametrize("result", [None, {}, {"type": "MOCK"}, {"type": "succeeded"}, {"type": "succeeded", "message": {}}])
def test_an_anthropic_line_that_says_nothing_clear_is_an_error_and_never_a_free_attempt(result):
    with pytest.raises(providers.UNREADABLE):
        providers.read_anthropic({"custom_id": "MOCK", "result": result})


def test_an_openai_error_is_free_unless_it_reports_tokens():
    line = {"custom_id": "MOCK", "response": {"status_code": 500, "body": {"error": {"code": "MOCK"}}}, "error": None}
    got = providers.read_openai(line)
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [0] * 5
    line["response"]["body"]["usage"] = {"input_tokens": 5, "output_tokens": 6}
    got = providers.read_openai(line)
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [5, 6, 0, 0, 5]  # untold writes at the dearest rate


@pytest.mark.parametrize("status", ["failed", "cancelled"])
def test_a_response_that_broke_off_may_be_billed(status):
    line = reply("sol61", "MOCK", "", tokens=(900, 80, 70, 0, 900))
    line["response"]["body"]["status"] = status
    got = providers.read_openai(line)
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [900, 80, 70, 0, 900]
    line["response"]["body"]["usage"] = None
    got = providers.read_openai(line)
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [None] * 5


def test_an_anthropic_reply_without_token_counts_keeps_its_answer():
    line = reply("opus55", "MOCK", "MOCK")
    for usage in (None, {}, {"input_tokens": None, "output_tokens": 5}, {"input_tokens": 5}):
        line["result"]["message"]["usage"] = usage
        got = providers.read_anthropic(line)
        assert (got["state"], got["text"]) == ("answer", "MOCK") and [got[k] for k in providers.TOKENS] == [None] * 5


@pytest.mark.parametrize("kind", ["errored", "expired", "canceled"])
def test_anthropic_requests_that_never_ran_are_no_reply_and_free(kind):
    got = providers.read_anthropic({"custom_id": "MOCK", "result": {"type": kind}})
    assert got["state"] == "none" and [got[k] for k in providers.TOKENS] == [0] * 5


@pytest.mark.parametrize("model", design.MODELS)
def test_tokens_and_their_price(model):
    """Dollars per million, typed in from the two price pages on 2027-01-01 and not read from design.py."""
    fresh, cached, written, made = (2, 2, 2, 10) if model.startswith("opus") else (1, 0.05, 1.25, 5)
    got = providers.READ[design.MODELS[model]["provider"]](reply(model, "MOCK", fenced({}), tokens=(100_000, 200, 150, 90_000, 4_000)))
    assert [got[k] for k in providers.TOKENS] == [100_000, 200, 150, 90_000, 4_000]
    paid = providers.cost(model, got["input"], got["output"], got["cached"], got["written"])
    assert paid == pytest.approx((6_000 * fresh + 90_000 * cached + 4_000 * written + 200 * made) / 1e6)

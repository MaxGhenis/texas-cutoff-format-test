"""The two batch APIs, each behind the same three calls, and what a request and a reply look like.

A request holds the prompt as its one user message, the model, the effort and an output limit. It has no
system prompt and no tools, so the prompt is everything we give the model.

`fetch` returns a finished batch as {"facts", "lines"}: the provider's own counts, and its result lines as they
came. `read_*` turn one line into a plain record:

    {"context", "state", "text", "problem", "served", "input", "output", "reasoning", "cached", "written"}

where `state` is "answer" when the model finished a reply, "cut" when it stopped early (the output limit or a
refusal), and "none" when the provider says that it made no reply. A line that says none of these, says two of
them at once, or holds a part we do not know raises an error, and nobody guesses what it means. The last five
count tokens, `cached` and `written` being parts of `input`. All five are None when the provider gives no usable
count. No message here repeats a provider's words.
"""

from __future__ import annotations

import io
import json
import os
import re

from .design import MAX_OUTPUT_TOKENS, MODELS

TOKENS = ("input", "output", "reasoning", "cached", "written")
UNREADABLE = (AttributeError, KeyError, TypeError, ValueError)  # what a line of an unknown form raises
STOPPED = {
    "max_tokens": "the output limit",
    "max_output_tokens": "the output limit",
    "model_context_window_exceeded": "the context limit",
    "refusal": "a refusal",
    "content_filter": "a refusal",
}


def cost(model: str, input: float, output: float, cached: float = 0, written: float = 0) -> float:
    m = MODELS[model]
    return ((input - cached - written) * m["input"] + cached * m["cached"] + written * m["written"] + output * m["output"]) / 1e6


def request(model: str, context: str, prompt: str) -> dict:
    """One line of a batch. Reasoning tokens count as output on both APIs."""
    m = MODELS[model]
    message = [{"role": "user", "content": prompt}]
    if m["provider"] == "anthropic":
        params = {
            "model": m["id"],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": m["effort"]},
            "messages": message,
        }
        return {"custom_id": context, "params": params}
    body = {
        "model": m["id"],
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "reasoning": {"effort": m["effort"]},
        "input": message,
        "store": False,
    }
    return {"custom_id": context, "method": "POST", "url": "/v1/responses", "body": body}


def record(context, state, text="", problem="", served="", tokens=(0, 0, 0, 0, 0)) -> dict:
    if not all(isinstance(x, str) for x in (context, text, served)):
        raise TypeError("a name or a text is missing")
    said = {"context": context, "state": state, "text": text, "problem": problem, "served": served}
    return said | dict(zip(TOKENS, tokens))


def stopped(reason) -> str:
    return f"the reply stopped early ({STOPPED[reason]})"


def known(items: list[dict], *kinds: str) -> list[dict]:
    if any(x["type"] not in kinds for x in items):
        raise ValueError("a part of an unknown kind")
    return items


def part(usage: dict, name: str) -> dict:
    return usage[name] if isinstance(usage.get(name), dict) else {}


def counted(*tokens) -> tuple:
    """The five counts, or five Nones unless each is a whole number and the parts fit inside their wholes."""
    good = all(type(n) is int and n >= 0 for n in tokens)
    return tokens if good and tokens[3] + tokens[4] <= tokens[0] and tokens[2] <= tokens[1] else (None,) * 5


def anthropic_tokens(usage: dict | None) -> tuple:
    u = usage or {}
    fresh, cached, written = u.get("input_tokens"), u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
    if not all(type(n) is int for n in (fresh, cached, written)):
        return (None,) * 5
    thinking = part(u, "output_tokens_details").get("thinking_tokens") or 0
    return counted(fresh + cached + written, u.get("output_tokens"), thinking, cached, written)


def openai_tokens(usage: dict | None) -> tuple:
    u = usage or {}
    read, made = part(u, "input_tokens_details"), part(u, "output_tokens_details")
    total, cached, written = u.get("input_tokens"), read.get("cached_tokens") or 0, read.get("cache_write_tokens")
    if not all(type(n) is int for n in (total, cached)):
        return (None,) * 5
    if written is None:  # not told, so at the dearest rate
        written = total - cached
    return counted(total, u.get("output_tokens"), made.get("reasoning_tokens") or 0, cached, written)


def read_anthropic(line: dict) -> dict:
    cid, kind = line["custom_id"], line["result"]["type"]
    if kind in ("errored", "expired", "canceled"):  # none of these is billed
        return record(cid, "none", problem=f"the provider made no reply ({kind})")
    if kind != "succeeded":
        raise ValueError("an unknown kind of result")
    msg = line["result"]["message"]
    tokens = anthropic_tokens(msg.get("usage"))
    parts = known(msg["content"], "text", "thinking", "redacted_thinking")
    text = "".join(b["text"] for b in parts if b["type"] == "text")
    if msg["stop_reason"] != "end_turn":
        return record(cid, "cut", text, stopped(msg["stop_reason"]), msg["model"], tokens)
    return record(cid, "answer", text, "", msg["model"], tokens)


def read_openai(line: dict) -> dict:
    cid, response = line["custom_id"], line.get("response")
    if response is None:
        if not (isinstance(line.get("error"), dict) and line["error"].get("code")):
            raise ValueError("neither a response nor an error")
        return record(cid, "none", problem="the provider made no reply (it never ran the request)")
    body, status = response.get("body") or {}, response["status_code"]
    tokens = openai_tokens(body.get("usage"))
    if type(status) is int and status >= 400:
        if body.get("status") or body.get("output"):
            raise ValueError("an error and a reply at once")
        return record(cid, "none", problem="the provider made no reply (an error)", tokens=tokens if body.get("usage") else (0,) * 5)
    if status == 200 and body["status"] in ("failed", "cancelled"):  # it ran for a while, and may be billed
        return record(cid, "none", problem="the provider made no reply (it broke off)", tokens=tokens)
    if status != 200 or body["status"] not in ("completed", "incomplete"):
        raise ValueError("an unknown kind of response")
    messages = [m for m in known(body["output"], "message", "reasoning") if m["type"] == "message" and m.get("phase") != "commentary"]
    parts = [p for m in messages for p in known(m["content"], "output_text", "refusal")]
    text = "".join(p["text"] for p in parts if p["type"] == "output_text")
    if body["status"] == "incomplete":
        return record(cid, "cut", text, stopped((body.get("incomplete_details") or {}).get("reason")), body["model"], tokens)
    if any(p["type"] == "refusal" for p in parts):
        return record(cid, "cut", text, stopped("refusal"), body["model"], tokens)
    return record(cid, "answer", text, "", body["model"], tokens)


def result_lines(text: str, replies: bool = False) -> list:
    """The lines of a downloaded file. One that is no JSON object stays the text it was, and so does one that sits in
    a file of `replies` and holds none: nobody can then read it as "no reply"."""
    out = []
    for raw in text.split("\n"):  # a reply can hold other characters that `splitlines` breaks at
        try:
            line = json.loads(raw)
        except (ValueError, RecursionError):
            line = None
        if raw.strip():
            out.append(line if isinstance(line, dict) and (line.get("response") or not replies) else raw)
    return out


class Anthropic:
    """The key comes from ANTHROPIC_API_KEY."""

    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic()

    def organization(self) -> str:
        return self.client.models.with_raw_response.list(limit=1).headers.get("anthropic-organization-id", "")

    def send(self, lines: list[dict]) -> str:
        # No retry: if a reply is lost, a second try could pay for a second batch.
        return self.client.with_options(max_retries=0).messages.batches.create(requests=lines).id

    def fetch(self, batch: str) -> dict | None:
        """A finished batch, or None while it runs."""
        b = self.client.messages.batches.retrieve(batch)
        if b.processing_status != "ended":
            return None
        # The bytes as they came, since the SDK's own reader stops at the first line that it cannot parse.
        lines = result_lines(self.client.messages.batches.results(batch).http_response.read().decode(errors="replace"))
        replies, n = sum(isinstance(x, dict) and part(x, "result").get("type") == "succeeded" for x in lines), b.request_counts
        failed = [getattr(n, k, None) for k in ("errored", "expired", "canceled")]
        failed = sum(failed) if all(type(x) is int for x in failed) else None
        facts = {"ran": True, "made": getattr(n, "succeeded", None), "replies": replies, "failed": failed, "errors": len(lines) - replies, "usage": None}
        return {"facts": facts, "lines": lines}


class OpenAI:
    """The key comes from OPENAI_API_KEY."""

    def __init__(self):
        import openai

        self.client = openai.OpenAI()

    def organization(self) -> str:
        return self.client.models.with_raw_response.list().headers.get("openai-organization", "")

    def send(self, lines: list[dict]) -> str:
        data = io.BytesIO("".join(json.dumps(x) + "\n" for x in lines).encode())
        up = self.client.files.create(file=("requests.jsonl", data), purpose="batch")
        return self.client.with_options(max_retries=0).batches.create(
            input_file_id=up.id, endpoint="/v1/responses", completion_window="24h"
        ).id

    def fetch(self, batch: str) -> dict | None:
        b = self.client.batches.retrieve(batch)
        if b.status not in ("completed", "expired", "failed", "cancelled"):
            return None
        for e in (b.errors.data or []) if b.errors else []:  # why OpenAI refused the whole batch, before any model ran
            print(f"{batch}: {e.code if re.fullmatch(r'[A-Za-z_]+', str(e.code)) else 'an error of an unknown form'}")
        replies, errors = (
            result_lines(self.client.files.content(file).text, kind) if file else []
            for file, kind in ((b.output_file_id, True), (b.error_file_id, False))
        )
        made, failed = (getattr(b.request_counts, k, None) for k in ("completed", "failed"))
        facts = {"ran": b.status != "failed", "made": made, "replies": len(replies), "failed": failed, "errors": len(errors)}
        return {"facts": facts | {"usage": b.usage.model_dump(mode="json", warnings=False) if b.usage else None}, "lines": replies + errors}


READ = {"anthropic": read_anthropic, "openai": read_openai}


def client(model: str):
    provider = MODELS[model]["provider"]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[provider]
    if not os.environ.get(key):
        raise SystemExit(f"{key} is not set")
    return {"anthropic": Anthropic, "openai": OpenAI}[provider]()

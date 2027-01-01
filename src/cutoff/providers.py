"""The two batch APIs, each behind the same four calls, and what a request and a reply look like.

A request holds the prompt as its one user message, the model, the effort and an output limit. It has no
system prompt and no tools, so the prompt is everything we give the model. `read_*` turn a provider's result
line into one plain record:

    {"context", "state", "text", "problem", "served", "input", "output", "reasoning", "cached", "written"}

where `state` is "answer" when the model finished a reply, "cut" when it stopped early (the output limit or a
refusal), and "none" when the provider returned no reply (an error, an expiry or a cancellation). The last five
count tokens, `cached` and `written` being parts of `input`. They are None when a reply came without them.
"""

from __future__ import annotations

import io
import json
import os

from .design import MAX_OUTPUT_TOKENS, MODELS


TOKENS = ("input", "output", "reasoning", "cached", "written")


class Incomplete(Exception):
    """A download that holds fewer replies than the provider says it made."""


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
    said = {"context": context, "state": state, "text": text, "problem": problem, "served": served}
    return said | dict(zip(TOKENS, tokens))


def read_anthropic(line: dict) -> dict:
    cid, result = line["custom_id"], line["result"]
    if result["type"] != "succeeded":
        return record(cid, "none", problem=f"the provider returned no reply ({result['type']})")
    msg = result["message"]
    u = msg["usage"]
    cached, written = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
    thinking = (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
    tokens = (u["input_tokens"] + cached + written, u["output_tokens"], thinking, cached, written)
    text = "".join(b["text"] for b in msg["content"] if b["type"] == "text")
    if msg["stop_reason"] != "end_turn":
        return record(cid, "cut", text, f"the reply stopped early ({msg['stop_reason']})", msg["model"], tokens)
    return record(cid, "answer", text, "", msg["model"], tokens)


def read_openai(line: dict) -> dict:
    cid, response = line["custom_id"], line.get("response") or {}
    body = response.get("body") or {}
    u = body.get("usage")
    if u:
        read, made = u.get("input_tokens_details") or {}, u.get("output_tokens_details") or {}
        tokens = (u["input_tokens"], u["output_tokens"], made.get("reasoning_tokens") or 0)
        tokens += (read.get("cached_tokens") or 0, read.get("cache_write_tokens") or 0)
    if response.get("status_code") != 200 or body.get("status") not in ("completed", "incomplete"):
        return record(cid, "none", problem="the provider returned no reply (error)", tokens=tokens if u else (0,) * 5)
    if not u:
        tokens = (None,) * 5
    messages = [m for m in body["output"] if m["type"] == "message" and m.get("phase") != "commentary"]
    parts = [p for m in messages for p in m["content"]]
    text = "".join(p["text"] for p in parts if p["type"] == "output_text")
    if body["status"] == "incomplete":
        why = (body.get("incomplete_details") or {}).get("reason", "unknown")
        return record(cid, "cut", text, f"the reply stopped early ({why})", body["model"], tokens)
    if any(p["type"] == "refusal" for p in parts):
        return record(cid, "cut", text, "the reply stopped early (refusal)", body["model"], tokens)
    return record(cid, "answer", text, "", body["model"], tokens)


def whole(lines: list[dict], replies: int, made: int) -> list[dict]:
    if replies != made:
        raise Incomplete(f"the download holds {replies} replies and the provider says it made {made}; collect again")
    return lines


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

    def fetch(self, batch: str) -> list[dict] | None:
        """Every result line once the batch has ended, or None while it runs."""
        b = self.client.messages.batches.retrieve(batch)
        if b.processing_status != "ended":
            return None
        out = [r.model_dump(mode="json") for r in self.client.messages.batches.results(batch)]
        return whole(out, sum(x["result"]["type"] == "succeeded" for x in out), b.request_counts.succeeded)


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

    def fetch(self, batch: str) -> list[dict] | None:
        b = self.client.batches.retrieve(batch)
        if b.status not in ("completed", "expired", "failed", "cancelled"):
            return None
        for e in (b.errors.data or []) if b.errors else []:
            print(f"{batch}: {e.code}")
        # Split on the newline alone: a reply's text can hold other characters that `splitlines` breaks at.
        replies, errors = (
            [json.loads(x) for x in self.client.files.content(fid).text.split("\n") if x.strip()] if fid else []
            for fid in (b.output_file_id, b.error_file_id)
        )
        return whole(replies + errors, len(replies), b.request_counts.completed)


READ = {"anthropic": read_anthropic, "openai": read_openai}


def client(model: str):
    provider = MODELS[model]["provider"]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[provider]
    if not os.environ.get(key):
        raise SystemExit(f"{key} is not set")
    return {"anthropic": Anthropic, "openai": OpenAI}[provider]()

"""The two batch APIs, each behind the same four calls, and what a request and a reply look like.

A request holds the prompt as its one user message, the model, the effort and an output limit. It has no
system prompt and no tools, so the prompt is everything the model reads. `read_*` turn a provider's result
line into one plain record:

    {"context", "state", "text", "problem", "served", "input", "output", "reasoning"}

where `state` is "answer" when the model finished a reply, "cut" when it stopped early (the output limit or a
refusal), and "none" when the provider returned no reply (an error, an expiry or a cancellation).
"""

from __future__ import annotations

import io
import json
import os

from .design import MAX_OUTPUT_TOKENS, MODELS

# Dollars per million tokens through the batch APIs, half the standard price, read on 2027-01-01:
# https://platform.claude.com/docs/en/about-claude/pricing and https://developers.openai.com/api/docs/pricing
PRICE = {"opus": {"input": 2.0, "output": 10.0}, "sol": {"input": 1.0, "output": 5.0}}


def cost(model: str, input_tokens: float, output_tokens: float) -> float:
    return (input_tokens * PRICE[model]["input"] + output_tokens * PRICE[model]["output"]) / 1e6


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


def record(context, state, text="", problem="", served="", tokens=(0, 0, 0)) -> dict:
    return {
        "context": context,
        "state": state,
        "text": text,
        "problem": problem,
        "served": served,
        "input": tokens[0],
        "output": tokens[1],
        "reasoning": tokens[2],
    }


def read_anthropic(line: dict) -> dict:
    cid, result = line["custom_id"], line["result"]
    if result["type"] != "succeeded":
        return record(cid, "none", problem=f"the provider returned no reply ({result['type']})")
    msg = result["message"]
    u = msg["usage"]
    tokens = (
        u["input_tokens"] + (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0),
        u["output_tokens"],
        (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0,
    )
    text = "".join(b["text"] for b in msg["content"] if b["type"] == "text")
    if msg["stop_reason"] != "end_turn":
        return record(cid, "cut", text, f"the reply stopped early ({msg['stop_reason']})", msg["model"], tokens)
    return record(cid, "answer", text, "", msg["model"], tokens)


def read_openai(line: dict) -> dict:
    cid, response = line["custom_id"], line.get("response") or {}
    body = response.get("body") or {}
    if response.get("status_code") != 200 or body.get("status") not in ("completed", "incomplete"):
        return record(cid, "none", problem="the provider returned no reply (error)")
    u = body.get("usage") or {}
    tokens = (
        u.get("input_tokens", 0),
        u.get("output_tokens", 0),
        (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0),
    )
    parts = [p for item in body["output"] if item["type"] == "message" for p in item["content"]]
    text = "".join(p["text"] for p in parts if p["type"] == "output_text")
    if body["status"] == "incomplete":
        why = (body.get("incomplete_details") or {}).get("reason", "unknown")
        return record(cid, "cut", text, f"the reply stopped early ({why})", body["model"], tokens)
    if any(p["type"] == "refusal" for p in parts):
        return record(cid, "cut", text, "the reply stopped early (refusal)", body["model"], tokens)
    return record(cid, "answer", text, "", body["model"], tokens)


class Anthropic:
    """The key comes from ANTHROPIC_API_KEY."""

    def __init__(self):
        import anthropic

        self.client = anthropic.Anthropic()

    def organization(self) -> str:
        return self.client.models.with_raw_response.list(limit=1).headers.get("anthropic-organization-id", "")

    def send(self, lines: list[dict]) -> str:
        return self.client.messages.batches.create(requests=lines).id

    def fetch(self, batch: str) -> list[dict] | None:
        """Every result line once the batch has ended, or None while it runs."""
        if self.client.messages.batches.retrieve(batch).processing_status != "ended":
            return None
        return [r.model_dump(mode="json") for r in self.client.messages.batches.results(batch)]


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
        return self.client.batches.create(
            input_file_id=up.id, endpoint="/v1/responses", completion_window="24h"
        ).id

    def fetch(self, batch: str) -> list[dict] | None:
        b = self.client.batches.retrieve(batch)
        if b.status not in ("completed", "expired", "failed", "cancelled"):
            return None
        for e in (b.errors.data or []) if b.errors else []:
            print(f"{batch}: {e.code}")
        out = []
        for fid in (b.output_file_id, b.error_file_id):
            if fid:
                out += [json.loads(x) for x in self.client.files.content(fid).text.splitlines() if x.strip()]
        return out


READ = {"opus": read_anthropic, "sol": read_openai}


def client(model: str):
    provider = MODELS[model]["provider"]
    key = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}[provider]
    if not os.environ.get(key):
        raise SystemExit(f"{key} is not set")
    return {"anthropic": Anthropic, "openai": OpenAI}[provider]()

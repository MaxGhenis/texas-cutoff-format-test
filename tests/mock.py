"""MOCK answers and provider replies. Every number here is made up."""

from __future__ import annotations

import json

from cutoff import batches, design, paths, registration
from cutoff.answer import QUANTILE_KEYS
from cutoff.jump import BINARY, KEYS, QUESTIONS


def answer(keys=KEYS, p=0.4, mid=50.0, notes="none", **extra) -> dict:
    """A complete MOCK answer. `p` is a probability or a function of (question, key)."""
    prob = p if callable(p) else lambda q, k: p
    nodes = {}
    for q in QUESTIONS:
        cells = {}
        for k in keys:
            cells[k] = {"p": prob(q, k)} if q in BINARY else dict(zip(QUANTILE_KEYS, (mid - 4, mid - 1, mid, mid + 1, mid + 4)))
        nodes[q] = {"forecasts": cells, "reasoning": "MOCK", "sources": []}
    return {"forecaster": {"model": "MOCK", "notes": notes}, "nodes": nodes, **extra}


def fenced(obj) -> str:
    return "MOCK preface\n```json\n" + json.dumps(obj, indent=1) + "\n```"


def reply(model: str, context: str, text: str, state="answer", served=None, tokens=(1000, 200, 50, 0, 0)) -> dict:
    """A MOCK result line in the model's provider's own form. `tokens` follows `providers.TOKENS`."""
    total, made, thought, cached, written = tokens
    served = served or design.MODELS[model]["id"]
    if design.MODELS[model]["provider"] == "anthropic":
        if state == "none":
            return {"custom_id": context, "result": {"type": "expired"}}
        usage = {"input_tokens": total - cached - written, "cache_creation_input_tokens": written or None, "cache_read_input_tokens": cached,
                 "output_tokens": made, "output_tokens_details": {"thinking_tokens": thought}}  # fmt: skip
        message = {"model": served, "stop_reason": "end_turn" if state == "answer" else "max_tokens", "usage": usage,
                   "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}]}  # fmt: skip
        return {"custom_id": context, "result": {"type": "succeeded", "message": message}}
    if state == "none":
        return {"custom_id": context, "response": {"status_code": 500, "body": {}}, "error": None}
    body = {
        "model": served,
        "status": "completed" if state == "answer" else "incomplete",
        "incomplete_details": None if state == "answer" else {"reason": "max_output_tokens"},
        "output": [{"type": "reasoning", "summary": []},
                   {"type": "message", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": total, "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
                  "output_tokens": made, "output_tokens_details": {"reasoning_tokens": thought}},
    }  # fmt: skip
    return {"custom_id": context, "response": {"status_code": 200, "body": body}, "error": None}


class API:
    """A MOCK provider. `script(context) -> (state, text)` says how each context comes back."""

    def __init__(self, model, script=None, org="MOCK-org"):
        self.model, self.org, self.sent, self.ended, self.tokens = model, org, {}, True, (1000, 200, 50, 0, 0)
        self.script = script or (lambda c: ("answer", fenced(answer(keys_of(c)))))

    def organization(self):
        return self.org

    def send(self, lines):
        bid = f"MOCK-{self.model}-{len(self.sent) + 1}"
        self.sent[bid] = lines
        return bid

    def fetch(self, batch):
        if not self.ended:
            return None
        out = []
        for line in reversed(self.sent[batch]):  # results come back in any order
            state, text = self.script(line["custom_id"])
            if state != "no line":
                out.append(reply(self.model, line["custom_id"], text, state, tokens=self.tokens))
        return finished(out)


def finished(lines, **other) -> dict:
    """A finished MOCK batch whose counts match its lines, unless `other` says otherwise."""
    replies = sum(x["result"]["type"] == "succeeded" if "result" in x else x["response"]["status_code"] == 200 for x in lines)
    errors = len(lines) - replies
    return {"facts": {"ran": True, "made": replies, "replies": replies, "failed": errors, "errors": errors, "usage": None} | other, "lines": lines}


def keys_of(context: str):
    cell = batches.contexts()[context]["cell"]
    return KEYS if cell == "all" else (cell,)


PLAIN = {}  # the files of a finished study in which every answer passes, once a test has made one


def run_study(monkeypatch, script=None):
    """Fill the output tables through the MOCK provider, skipping the registration and prompt files."""
    monkeypatch.setattr(registration, "check", lambda: None)
    monkeypatch.setattr(batches, "prompt_text", lambda prompt, digest: "MOCK")
    if script is None and PLAIN:
        for (root, name), data in PLAIN.items():
            path = getattr(paths, root) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return
    for model in design.MODELS:
        api = API(model, script)
        while batches.choose(model):
            batches.send(model, 1e6, "MOCK-org", None, api)
            batches.collect(model, api=api)
    if script is None:
        for root in ("PRIVATE", "OUTPUTS"):
            folder = getattr(paths, root)
            PLAIN.update({(root, p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()})

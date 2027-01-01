"""Read one answer's forecasts out of the text a model returned.

The answer is the last fenced block that holds "nodes", or the text from its first "{" to its last "}"
when no block does. We parse it as written. If that fails, we drop commas that stand before a closing
bracket and parse once more. An object that names a key twice fails. The answer passes when it gives a number for every question at every share its
prompt asked for: a probability from 0 to 1, or five Talarico quantiles that never decrease and stay within
30 to 70. Anything else in the answer, such as an extra key, is ignored. The rule is the same in both arms.
"""

from __future__ import annotations

import json
import re

from .jump import BINARY, KEYS, QUANTILES, QUESTIONS, SENATE_BOUNDS

FENCE = re.compile(r"```[a-zA-Z]*[ \t]*\n(.*?)```", re.S)
TRAILING_COMMA = re.compile(r",(\s*[}\]])")
QUANTILE_KEYS = tuple(f"p{round(q * 100):02d}" for q in QUANTILES)


class AnswerError(ValueError):
    """The answer fails. The message is one of a few fixed forms and never quotes the model."""


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise AnswerError("the JSON names a key twice")
    return out


def _load(text: str):
    try:
        return json.loads(text, object_pairs_hook=_unique)
    except AnswerError:
        raise
    except (ValueError, RecursionError):  # not JSON, a number too long to read, or nested too deep
        return None


def extract(text: str) -> dict:
    blocks = [b for b in FENCE.findall(text) if '"nodes"' in b]
    if blocks:
        body = blocks[-1]
    elif "{" in text and "}" in text:
        body = text[text.index("{") : text.rindex("}") + 1]
    else:
        raise AnswerError("no JSON object")
    obj = _load(body)
    if obj is None:
        obj = _load(TRAILING_COMMA.sub(r"\1", body))
    if not isinstance(obj, dict):
        raise AnswerError("the JSON does not parse as an object")
    return obj


def _number(x, lo: float, hi: float, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
        raise AnswerError(f"{where}: no number")
    if not lo <= x <= hi:
        raise AnswerError(f"{where}: out of range")
    return float(x)


def forecasts(text: str, keys: tuple[str, ...]) -> dict[tuple[str, str], float | list[float]]:
    """{(question, share key): probability, or five quantiles} for every share the prompt asked for."""
    assert keys and set(keys) <= set(KEYS)
    nodes = extract(text).get("nodes")
    out = {}
    for q in QUESTIONS:
        for key in keys:
            where = f"{q} at {key}"
            try:
                cell = nodes[q]["forecasts"][key]
                if q in BINARY:
                    out[q, key] = _number(cell["p"], 0.0, 1.0, where)
                else:
                    values = [_number(cell[p], *SENATE_BOUNDS, where) for p in QUANTILE_KEYS]
                    if any(b < a for a, b in zip(values, values[1:])):
                        raise AnswerError(f"{where}: quantiles decrease")
                    out[q, key] = values
            except (KeyError, TypeError):
                raise AnswerError(f"{where}: missing") from None
    return out

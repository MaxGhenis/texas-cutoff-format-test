"""Read one answer's forecasts out of the text a model returned.

The answer is the last fenced block that holds "nodes", or the text from its first "{" to its last "}"
when no block does. Windows line endings count as plain ones. We parse the answer as written. If that fails,
we drop each comma that follows a value and stands before a closing bracket, and parse once more. An object
that names a key twice fails, and so does `NaN` or `Infinity`, which JSON lacks. The answer passes when it
gives a number for every question at every share its prompt asked for: a probability from 0 to 1, or five
Talarico quantiles that never decrease and stay within 30 to 70. Anything else in the answer, such as an extra
key, is ignored. The rule is the same in both arms.
"""

from __future__ import annotations

import json
import re

from .jump import BINARY, KEYS, QUANTILES, QUESTIONS, SENATE_BOUNDS

FENCE = re.compile(r"```[a-zA-Z]*[ \t]*\n(.*?)```", re.S)
# A string, with any trailing comma after it, or the end of another value and its trailing comma.
TRAILING_COMMA = re.compile(r'("(?:[^"\\]|\\.)*")(?:\s*,(?=\s*[}\]]))?|([}\]0-9a-z])\s*,(?=\s*[}\]])', re.S)
QUANTILE_KEYS = tuple(f"p{round(q * 100):02d}" for q in QUANTILES)


class AnswerError(ValueError):
    """The answer fails. The message is one of a few fixed forms and never quotes the model."""


def _unique(pairs):
    out = dict(pairs)
    if len(out) != len(pairs):
        raise AnswerError("the JSON names a key twice")
    return out


def _no_constant(name: str):
    raise ValueError(name)


def _load(text: str):
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_no_constant)
    except AnswerError:
        raise
    except (ValueError, RecursionError):  # not JSON, a number too long to read, or nested too deep
        return None


def extract(text: str) -> dict:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    blocks = [b for b in FENCE.findall(text) if '"nodes"' in b]
    if blocks:
        body = blocks[-1]
    elif "{" in text and "}" in text:
        body = text[text.index("{") : text.rindex("}") + 1]
    else:
        raise AnswerError("no JSON object")
    obj = _load(body)
    if obj is None:
        obj = _load(TRAILING_COMMA.sub(lambda m: m[1] or m[2], body))
    if not isinstance(obj, dict):
        raise AnswerError("the JSON does not parse as an object")
    return obj


def _number(x, lo: float, hi: float, where: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)) or x != x:
        raise AnswerError(f"{where}: no number")
    if not lo <= x <= hi:
        raise AnswerError(f"{where}: out of range")
    return float(x)


def checked(question: str, value, where: str) -> float | list[float]:
    """A probability, or a list of five quantiles, once it is a number or numbers within bounds and in order."""
    if question in BINARY:
        return _number(value, 0.0, 1.0, where)
    if not isinstance(value, list) or len(value) != len(QUANTILE_KEYS):
        raise AnswerError(f"{where}: missing")
    values = [_number(x, *SENATE_BOUNDS, where) for x in value]
    if any(b < a for a, b in zip(values, values[1:])):
        raise AnswerError(f"{where}: quantiles decrease")
    return values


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
                out[q, key] = checked(q, cell["p"] if q in BINARY else [cell[p] for p in QUANTILE_KEYS], where)
            except (KeyError, TypeError):
                raise AnswerError(f"{where}: missing") from None
    return out

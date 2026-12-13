"""Read a context's answer: the JSON object its final message carries, checked against the template
its brief gave it.

A grid context answers every question at the six cells; an isolated context answers at its one cell
and restates its scenario. `parse` checks a filled template and raises `ResponseError` with every
problem it finds. `read_answer` reads an answer as written first; only an answer that fails gets the
registered repairs, the same in every arm, before `parse` checks it again. `extract_json` takes the
answer from the last fenced block that holds a key in quotes, "nodes" for a context; a dry run's answer
reads through it too, by its own key, "prior_context".
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field

from .jump import BINARY, CELLS, KEYS, QUANTILES, QUANTITY, QUESTIONS, SENATE_BOUNDS

QUANTILE_KEYS = tuple(f"p{round(q * 100):02d}" for q in QUANTILES)
SHARE_TOLERANCE = 0.05  # a restated share within this of the assigned one counts as the same scenario


class ResponseError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__(f"{len(problems)} problem(s):\n" + "\n".join(f"- {p}" for p in problems))
        self.problems = problems


@dataclass
class Answer:
    """A checked answer. `values[question][key]` is a probability (yes/no questions) or the five
    quantiles in order (Talarico's share)."""

    values: dict[str, dict[str, object]]
    forecaster: dict = field(default_factory=dict)
    scenario: dict | None = None
    reasoning: dict[str, str] = field(default_factory=dict)


_PLAIN = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _number(x) -> float | None:
    """A JSON number, or a string that holds one plain decimal number and nothing else. A string with a
    percent sign or a thousands or decimal comma does not count: "1%" is not 0.01 or 1."""
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, str):
        x = x.strip()
        if not _PLAIN.fullmatch(x):
            return None
    elif not isinstance(x, (int, float)):
        return None
    try:
        v = float(x)
    except (OverflowError, ValueError):
        return None
    return v if math.isfinite(v) else None


def expected_winner(cell: float) -> str:
    return "hinojosa" if cell > 50.0 else "abbott"


def template(keys: tuple[str, ...], cell: float | None = None) -> dict:
    """The keys of the template a brief gives (`scripts/make_briefs.py`), as nested dicts whose leaves
    are None: the forecaster's fields, each question's forecasts at `keys`, reasoning and sources, and
    for an isolated context (`cell` given) the scenario."""
    def value(q: str) -> dict:
        return dict.fromkeys(QUANTILE_KEYS) if q in QUANTITY else {"p": None}

    spec: dict = {
        "forecaster": {"model": None, "prior_context": None, "notes": None},
        "nodes": {q: {"forecasts": {k: value(q) for k in keys}, "reasoning": None, "sources": None} for q in QUESTIONS},
    }
    if cell is not None:
        spec["scenario"] = {"hinojosa_share": None, "winner": None}
    return spec


def _strays(obj, spec, where: str = "") -> list[tuple[dict, str, str]]:
    """(the object, the key, where it sits) for each key the template lacks, at every level. `where`
    names template keys only: a stray key is the model's own text."""
    out: list[tuple[dict, str, str]] = []
    if isinstance(obj, dict) and isinstance(spec, dict):
        for key in list(obj):
            if key in spec:
                out += _strays(obj[key], spec[key], f"{where}.{key}" if where else key)
            else:
                out.append((obj, key, where))
    return out


def parse(obj, keys: tuple[str, ...], cell: float | None = None) -> Answer:
    """Check a parsed answer. `keys` are the forecast keys its template had (the six cells, or one);
    `cell` is the assigned share of an isolated context, whose answer must restate its scenario. The
    answer may hold no key its template lacks, at any level, so no forecast sits outside the places
    the template gives one. The model's name, notes, reasoning and sources may stay empty, and hold
    text (sources, a list of text) when filled."""
    if not isinstance(obj, dict) or not isinstance(obj.get("nodes"), dict):
        raise ResponseError(["the answer must be an object with a 'nodes' object"])
    problems: list[str] = []
    strays: dict[str, int] = {}
    for _, _, where in _strays(obj, template(keys, cell)):
        strays[where] = strays.get(where, 0) + 1
    for where, n in sorted(strays.items()):
        problems.append(f"{where or 'the answer'}: {n} key(s) the template lacks")
    out = Answer(values={})
    out.forecaster = obj.get("forecaster") if isinstance(obj.get("forecaster"), dict) else {}
    prior = out.forecaster.get("prior_context")
    if not isinstance(prior, str) or not prior.strip():
        problems.append("forecaster.prior_context: required; describe anything beyond the brief, or write 'none'")
    for name in ("model", "notes"):
        if out.forecaster.get(name) is not None and not isinstance(out.forecaster[name], str):
            problems.append(f"forecaster.{name}: must be text, got {_shown(out.forecaster[name])}")
    nodes = obj["nodes"]
    for q in QUESTIONS:
        item = nodes.get(q)
        forecasts = item.get("forecasts") if isinstance(item, dict) else None
        if not isinstance(forecasts, dict):
            problems.append(f"{q}: missing, or 'forecasts' missing")
            continue
        vals: dict[str, object] = {}
        for key in keys:
            v = forecasts.get(key)
            if not isinstance(v, dict):
                problems.append(f"{q}[{key}]: missing")
                continue
            checked = _check_value(q, v, f"{q}[{key}]", problems)
            if checked is not None:
                vals[key] = checked
        out.values[q] = vals
        reasoning, sources = item.get("reasoning"), item.get("sources")
        if reasoning is not None and not isinstance(reasoning, str):
            problems.append(f"{q}.reasoning: must be text, got {_shown(reasoning)}")
        if sources is not None and not (isinstance(sources, list) and all(isinstance(x, str) for x in sources)):
            problems.append(f"{q}.sources: must be a list of text, got {_shown(sources)}")
        out.reasoning[q] = reasoning if isinstance(reasoning, str) else ""
    if cell is not None:
        out.scenario = obj.get("scenario") if isinstance(obj.get("scenario"), dict) else None
        problems += _scenario_problems(out.scenario, cell)
    if problems:
        raise ResponseError(problems)
    return out


def _shown(value) -> str:
    """How a problem shows a value the model wrote: by its kind and size, never the value. Problems go to
    the public tables, and a model's text, or a number it writes, can quote its evidence file."""
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, str):
        return f"a string of {len(value)} characters"
    if isinstance(value, (list, dict)):
        return f"a {type(value).__name__} of {len(value)} items"
    return type(value).__name__


def _check_value(question: str, v: dict, where: str, problems: list[str]):
    if question in BINARY:
        p = _number(v.get("p"))
        if p is None or not 0.0 <= p <= 1.0:
            problems.append(f"{where}: p must be a probability from 0 to 1, got {_shown(v.get('p'))}")
            return None
        return p
    if question in QUANTITY:
        xs = [_number(v.get(k)) for k in QUANTILE_KEYS]
        if any(x is None for x in xs):
            missing = [k for k, x in zip(QUANTILE_KEYS, xs) if x is None]
            problems.append(f"{where}: quantiles {list(QUANTILE_KEYS)} must all be numbers; {missing} are not")
            return None
        lo, hi = SENATE_BOUNDS
        falls = sum(b < a for a, b in zip(xs, xs[1:]))
        if falls:
            problems.append(f"{where}: quantiles must not decrease; {falls} of {len(xs) - 1} steps do")
            return None
        if xs[0] < lo or xs[-1] > hi:
            outside = sum(not lo <= x <= hi for x in xs)
            problems.append(f"{where}: quantiles must lie in [{lo}, {hi}]; {outside} of {len(xs)} do not")
            return None
        return xs
    raise KeyError(question)


def _scenario_problems(scenario: dict | None, cell: float) -> list[str]:
    """An isolated context restates its scenario after its forecasts. A missing or different scenario
    fails the answer: the context may have forecast under another one."""
    if scenario is None:
        return ["scenario: missing; restate Hinojosa's share and the winner"]
    problems = []
    share = _number(scenario.get("hinojosa_share"))
    if share is not None and 0.0 < share < 1.0:
        share *= 100.0  # a share written as a fraction
    if share is None or abs(share - cell) > SHARE_TOLERANCE:
        problems.append(f"scenario.hinojosa_share: {_shown(scenario.get('hinojosa_share'))} is not the assigned {cell:g}")
    winner = scenario.get("winner")
    right = expected_winner(cell)
    if not names_winner(winner, right):
        problems.append(f"scenario.winner: {_shown(winner)} is not {right.title()}'s surname or full name")
    return problems


FIRST_NAMES = {"hinojosa": ("gina",), "abbott": ("greg", "gregory")}
PARTY = {"hinojosa": ("d", "dem", "democrat", "democratic"), "abbott": ("r", "rep", "gop", "republican")}
# Titles may stand before the name and never after it: the office at stake, won or held ("Governor",
# "Gov.-elect", "Incumbent"), "State", "Representative" and honorifics. "Elect" counts only right after "Gov."
# or "Governor", as in "Governor Elect" or "Gov.-elect": alone it can be a call to vote, and after any other
# word ("Representative-Elect") it names no office at stake. The state (STATE) may stand before the name, in a
# label's parentheses after the label ("(D-TX)") or, joined to it by a dash, before it ("(TX-D)"), or right
# after a label outside parentheses that follows the name (", D TX"). A word of a candidate's own party (PARTY)
# is that candidate's label wherever it stands, in or out of parentheses, before or after the name. So "rep" is
# Abbott's label everywhere and never his title. A party word and the state that a run of plain punctuation and
# spaces holding a dash joins, in either order ("R-TX", "Rep.,-TX", "TX-R"), make a label for both candidates,
# as in parentheses, and the state goes with it. For Hinojosa "rep" in parentheses, or joined to the state by a
# dash, is the rival's party and fails; outside them and without that dash it is her seat ("State Rep."), a
# title, so it may stand before her name only. Every other title, the state and the labels count the same for
# both candidates. The seat is the one difference between counterpart forms: "Rep." before Hinojosa's name
# passes as her office, while "Dem." before Abbott's name names no office, is the rival's label, and fails. A
# hyphen (U+2010), a non-breaking hyphen (U+2011) and an en dash (U+2013) read as "-"; any other dash fails the
# text.
TITLES = ("gov", "governor", "elect", "incumbent", "state", "rep", "representative", "mr", "ms", "mrs", "dr")
STATE = ("tx", "texas")
HYPHENS = str.maketrans(dict.fromkeys("\u2010\u2011\u2013", "-"))
PLAIN = re.compile(r"[A-Za-z\s.,()'-]*")
_PARENS = re.compile(r"(\([^()]*\))")
PARTY_WORDS = frozenset(w for labels in PARTY.values() for w in labels)


def _joined(words: list[str], runs: list[str]) -> list[bool]:
    """For each word, whether a dash joins it to a party word or the state: `runs[i]` is the run of plain
    punctuation and spaces between `words[i]` and `words[i + 1]`, and a run that holds a dash joins a party
    word and the state beside it, in either order ("Rep-TX", "Rep,-TX", "TX-Rep", "Texas-R")."""
    joined = [False] * len(words)
    for i, run in enumerate(runs):
        a, b = words[i], words[i + 1]
        if "-" in run and ((a in PARTY_WORDS and b in STATE) or (a in STATE and b in PARTY_WORDS)):
            joined[i] = joined[i + 1] = True
    return joined


def _winner_words(winner: str) -> list[tuple[str, bool]] | None:
    """The winner's words in order, each marked True when it is a party label written as one: in
    parentheses, or joined to the state by a dash outside them ("R-TX", "TX-R"), the state dropped either
    way; None when parentheses hold anything but one party label, or do not pair. In parentheses the state may
    follow the label ("(D-TX)", "(D TX)") or, joined to it by a dash, stand before it ("(TX-D)")."""
    out: list[tuple[str, bool]] = []
    for part in _PARENS.split(winner.lower()):
        pieces = re.split(r"([a-z]+)", part)
        words, runs = pieces[1::2], pieces[2:-1:2]
        if part.startswith("("):
            if len(words) == 2 and words[1] in STATE:
                words = words[:1]
            elif len(words) == 2 and _joined(words, runs) == [True, True]:
                words = words[1:]
            if len(words) != 1 or words[0] not in PARTY_WORDS:
                return None
            out.append((words[0], True))
        elif "(" in part or ")" in part:
            return None
        else:
            for word, joined in zip(words, _joined(words, runs)):
                if not (joined and word in STATE):  # the state a dash joins to a party word goes
                    out.append((word, joined))
    return out


def names_winner(winner, surname: str) -> bool:
    """Whether `winner` is the candidate's surname, or first name and surname, case, spacing and plain
    punctuation aside. Before the name may stand titles (TITLES), the state (STATE) and at most one own
    party label; after it, at most one own party label and nothing else. A title is "Gov.", "Governor",
    "Incumbent", "State", "Rep." (Hinojosa's seat only), "Representative" or an honorific, and "Elect" right
    after "Gov." or "Governor" ("Governor-Elect", "Gov. Elect"), never alone or after another word: "Elect
    Greg Abbott" and "Representative-Elect Greg Abbott" fail. The label is any word of the candidate's own
    party (PARTY): in parentheses, alone or with the state ("(D-TX)", "(TX-D)", "(Rep.)"); joined to the
    state, in either order, by a run of plain punctuation and spaces that holds a dash ("R-TX Greg Abbott",
    "TX-R Greg Abbott", "Rep.,-TX Greg Abbott"); or alone outside parentheses ("Democratic", "Rep."), where
    the state may follow it after the name (", R TX"). So "Greg Abbott, Rep." passes like "Gina Hinojosa,
    Dem.", and "Rep. Republican Greg Abbott" fails like "Dem. Democratic Gina Hinojosa". For Hinojosa "Rep."
    is no label of hers: outside parentheses it is her seat, a title, so "Rep. Gina Hinojosa" and "Rep TX
    Gina Hinojosa" pass and "Gina Hinojosa, Rep." fails; inside parentheses, or joined to the state by a
    dash, it is the rival's party, so "(Rep.) Gina Hinojosa", "Rep-TX Gina Hinojosa" and "TX-Rep Gina
    Hinojosa" fail, as "(Dem.) Greg Abbott", "Dem-TX Greg Abbott" and "TX-Dem Greg Abbott" do. Her seat makes
    the one kind of wording that the two candidates' rules treat differently: "Rep" or "Rep." before
    Hinojosa's name, outside parentheses and ahead of "Gina" when the wording gives it, gets the verdict the
    wording gets without that word, and its counterpart, "Dem" or "Dem." before Abbott's name, fails, as
    "Dem. Greg Abbott" does. In three places the seat does not read that way: joined to the state by a dash, on
    either side, it is the rival's label, and the wording fails ("Rep,-TX Gina Hinojosa", "TX-Rep Gina
    Hinojosa"); doubled beside the state, it passes ("TX Rep-Rep Gina Hinojosa"), though dropping either "Rep"
    joins the other to the state by the dash, and that wording fails ("TX -Rep Gina Hinojosa"); and
    between "Gov." or "Governor" and "Elect" it leaves "Elect" after a word other than the office, and the
    wording fails ("Gov. Rep. Elect Gina Hinojosa"). "Incumbent" and "Elect" count the same for both. The text may
    hold only letters, spaces and . , ( ) ' -, where a hyphen, a non-breaking hyphen or an en dash reads as
    "-", so "Greg Abbott (R-TX)" passes with an en dash, and any other dash fails the text, so it fails with
    an em dash. "Hinojosa?" names no winner, and neither does "Hinojosa did not win". A title after the name
    fails: "Greg Abbott (incumbent)"."""
    if not isinstance(winner, str):
        return False
    winner = winner.translate(HYPHENS)
    if not PLAIN.fullmatch(winner):
        return False
    words = _winner_words(winner)
    if words is None or (surname, False) not in words:
        return False
    at = words.index((surname, False))
    before, after = words[:at], words[at + 1 :]
    if before and before[-1][0] in FIRST_NAMES[surname] and not before[-1][1]:
        before = before[:-1]

    def own_label(word: tuple[str, bool]) -> bool:
        return word[0] in PARTY[surname]  # in or out of parentheses: Abbott's "Rep." is his label

    def title(i: int, word: tuple[str, bool]) -> bool:
        if word[1]:
            return False
        if word[0] == "elect":  # "Governor-elect", never "Elect" alone
            return i > 0 and before[i - 1] in (("gov", False), ("governor", False))
        return word[0] in TITLES or word[0] in STATE

    if sum(map(own_label, before)) > 1:
        return False
    if not all(own_label(w) or title(i, w) for i, w in enumerate(before)):
        return False
    if len(after) == 2 and not after[0][1] and after[1] in [(s, False) for s in STATE]:
        after = after[:1]  # ", D TX" after the name
    return not after or (len(after) == 1 and own_label(after[0]))


# ----------------------------------------------------------------------------------------- extraction

_FENCE = re.compile(r"^[ \t]*```[^\n`]*\n(.*?)\n[ \t]*```", re.S | re.M)

# The registered repairs, the two that github.com/MaxGhenis/alaska-senate-brief-experiment registered
# (its src/i86/response.py). `read_answer`
# reads an answer as written first and returns it unrepaired when `parse` accepts it. Only an answer
# that fails gets the repairs, the same in every arm, before `parse` checks it again. Each mends a slip
# that carries no forecast, and nothing else:
# - a comma that follows an element and has only white space between it and a closing brace or bracket,
#   outside strings, goes, when the JSON parses only without it;
# - a key that the template lacks, at any level of the answer, goes when its value holds no object
#   (null, text, a number, true or false, or a list with no object in it at any depth): only an object
#   can hold a forecast. This study applies it at every level of the template.
# An answer that needs any other change fails. `cutoff analyze` reports the results without the repaired
# answers beside the main ones.


def _strip_trailing_commas(text: str) -> tuple[str, list[str]]:
    """`text` without each comma that, outside strings, follows an element and has only white space
    between it and a closing brace or bracket; and the text just before each comma removed. A comma
    after `{`, `[`, `:` or another comma stays: it follows no element."""
    out: list[str] = []
    removed: list[str] = []
    in_string = escaped = False
    comma: tuple[int, int] | None = None
    prev = ""
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string, prev = False, '"'
        elif ch == '"':
            in_string, comma = True, None
        elif ch in "}]" and comma is not None:
            out[comma[0]] = ""
            removed.append(text[max(0, comma[1] - 40) : comma[1] + 1])
            comma, prev = None, ch
        elif ch == ",":
            comma = (len(out), i) if prev == '"' or prev in ("}", "]") or prev.isalnum() else None
            prev = ch
        elif not ch.isspace():
            comma, prev = None, ch
        out.append(ch)
    return "".join(out), removed


MAX_DEPTH = 32  # the template nests five deep; an answer may nest objects and lists no deeper than this


def _depth(text: str) -> int:
    """The deepest nesting of objects and lists in `text`, counting brackets outside strings."""
    depth = deepest = 0
    in_string = escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            deepest = max(deepest, depth)
        elif ch in "}]":
            depth -= 1
    return deepest


def _decode(text: str) -> object:
    """`json.loads`, but an answer that nests past `MAX_DEPTH`, names a key twice in one object, or holds
    NaN or an infinite number at any depth fails: deep nesting would exhaust Python's recursion, a parser
    keeps only the last of two members with one name, so a second `forecasts` could hide the first, and
    NaN, Infinity and -Infinity are not JSON, nor is a number too large for a float, which reads as
    infinite. Each failure is one fixed problem with its count, so the repair never drops such a value."""
    if _depth(text) > MAX_DEPTH:
        raise ResponseError([f"the answer's JSON nests deeper than {MAX_DEPTH} levels"])
    repeats = nonfinite = 0

    def pairs(items: list[tuple[str, object]]) -> dict:
        nonlocal repeats
        obj = dict(items)
        repeats += len(items) - len(obj)
        return obj

    def constant(name: str) -> None:  # NaN, Infinity or -Infinity
        nonlocal nonfinite
        nonfinite += 1

    def number(digits: str) -> float:
        nonlocal nonfinite
        value = float(digits)
        nonfinite += not math.isfinite(value)
        return value

    obj = json.loads(text, object_pairs_hook=pairs, parse_constant=constant, parse_float=number)
    problems = []
    if repeats:
        problems.append(f"the answer's JSON names a key twice in one object, {repeats} time(s)")
    if nonfinite:
        problems.append(f"the answer's JSON holds NaN or an infinite number, {nonfinite} time(s)")
    if problems:
        raise ResponseError(problems)
    return obj


def _loads(text: str) -> tuple[object, list[dict]]:
    try:
        return _decode(text), []
    except json.JSONDecodeError as exc:
        fixed, removed = _strip_trailing_commas(text)
        if not removed:
            raise
        try:
            obj = _decode(fixed)
        except json.JSONDecodeError:
            raise exc from None
        return obj, [{"repair": "trailing_comma", "count": len(removed), "before": removed}]


def extract_json(text: str, repairs: list | None = None, repair: bool = True, key: str = "nodes") -> dict:
    """The answer in a final message: its last fenced block whose text holds `key` in quotes ("nodes", the
    template's key for a context's questions, unless a caller names another), whatever the block's tag;
    with no such block, the text from the first "{" to the last "}". A block that spells the key with an
    escape ("node\\u0073") is not chosen, so an earlier block that writes it plainly is read instead. Only
    the chosen block counts: when it does not parse, the answer fails, and no earlier block stands in for
    it. With `repair`, a block that parses only without its trailing commas is read without them. Read
    either way, a block fails when an object in it names a key twice, it nests deeper than `MAX_DEPTH`, or
    it holds NaN or an infinite number (`_decode`).
    A dry run's answer reads the same way, by its own key, "prior_context" (`dryrun.answer_problems`)."""

    def load(t: str) -> tuple[object, list[dict]]:
        try:
            return _loads(t) if repair else (_decode(t), [])
        except ResponseError:
            raise
        except json.JSONDecodeError as exc:  # its position only: its message can quote a character
            raise ResponseError([f"the answer's JSON does not parse at line {exc.lineno}, column {exc.colno}"]) from exc
        except ValueError as exc:  # the integer-length limit json.loads enforces
            raise ResponseError(["the answer's JSON does not parse: a number has too many digits"]) from exc

    blocks = [b for b in _FENCE.findall(text) if f'"{key}"' in b]
    if blocks:
        candidate = blocks[-1]
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ResponseError(["no JSON object found in the answer"])
        candidate = text[start : end + 1]
    obj, fixes = load(candidate)
    if repairs is not None:
        repairs.extend(fixes)
    return obj


def _holds_object(value) -> bool:
    if isinstance(value, dict):
        return True
    return isinstance(value, list) and any(_holds_object(v) for v in value)


def drop_strays(obj, keys: tuple[str, ...], cell: float | None = None) -> list[dict]:
    """Drop from a parsed answer, in place, each key its template lacks, at any level, whose value holds
    no object; return a record of each."""
    fixes: list[dict] = []
    if not isinstance(obj, dict):
        return fixes
    for parent, key, where in _strays(obj, template(keys, cell)):
        if not _holds_object(parent[key]):
            fixes.append({"repair": "dropped_key", "where": where or "the answer", "key": key, "value": parent.pop(key)})
    return fixes


def read_answer(text: str, keys: tuple[str, ...], cell: float | None = None) -> tuple[Answer, list[dict]]:
    """A final message's checked answer and a record of each repair made (none when the answer passes
    as written). Raises `ResponseError` when the answer fails even after the registered repairs."""
    repairs: list[dict] = []
    obj = extract_json(text, repairs)
    if not repairs:  # it parses as written: check it as written first
        try:
            return parse(copy.deepcopy(obj), keys, cell), []
        except ResponseError:
            pass
    repairs += drop_strays(obj, keys, cell)
    return parse(obj, keys, cell), repairs


def keys_for(arm: str, cell_key: str) -> tuple[tuple[str, ...], float | None]:
    """The forecast keys and assigned cell of a context, from its arm and its row's `cell`."""
    if arm == "grid":
        return KEYS, None
    return (cell_key,), CELLS[KEYS.index(cell_key)]

"""Fix run 8 checks of the answer reader. A3: an answer that holds NaN or an infinite number fails at any
depth with one fixed, counted problem, even where the registered repair would drop the key that holds it,
and a dry run's answer fails the same way. E1: the winner verdict table of fix run 8, and the counterpart
rule: each new wording gets one verdict for both candidates. Every answer here is MOCK text."""

from __future__ import annotations

import itertools
import json

import pytest

from cutoff import dryrun
from cutoff import response as R
from cutoff.jump import BINARY, KEYS, QUESTIONS

RIVAL = {"hinojosa": "abbott", "abbott": "hinojosa"}
NAME = {"hinojosa": "Gina Hinojosa", "abbott": "Greg Abbott"}
CELL = 53.0
KEY = ("dem_53.0",)


def answer(keys=KEYS, cell=None, winner=None) -> dict:
    """A MOCK answer that passes, for a grid context or (with `cell`) an isolated one."""
    nodes = {}
    for question in QUESTIONS:
        if question in BINARY:
            fc = {k: {"p": 0.4} for k in keys}
        else:
            fc = {k: dict(zip(R.QUANTILE_KEYS, (44.0, 47.0, 49.0, 51.0, 54.0))) for k in keys}
        nodes[question] = {"forecasts": fc, "reasoning": "MOCK", "sources": ["MOCK"]}
    obj = {"forecaster": {"prior_context": "none", "notes": "MOCK"}, "nodes": nodes}
    if cell is not None:
        obj["scenario"] = {"hinojosa_share": cell, "winner": winner or R.expected_winner(cell).title()}
    return obj


# ------------------------------------------------------------------------- A3: NaN and infinite numbers


def nonfinite(n: int) -> str:
    return f"the answer's JSON holds NaN or an infinite number, {n} time(s)"


CONSTANTS = ("NaN", "Infinity", "-Infinity")
MARK = "@MOCK-CONSTANT@"
Q, B = QUESTIONS[0], BINARY[0]  # Talarico's share, a yes/no question


def _set(path):
    def put(obj):
        *parents, last = path
        for p in parents:
            obj = obj[p]
        obj[last] = MARK

    return put


# Where the value sits: strays the repair would drop (at the top, in the forecaster, in a question, in a
# forecast, deep in a list), and template places that hold text or a number.
PLACES = {
    "stray at the top": _set(("mock",)),
    "stray in forecaster": _set(("forecaster", "mock")),
    "stray in a question": _set(("nodes", B, "mock")),
    "stray in a forecast": _set(("nodes", B, "forecasts", KEY[0], "mock")),
    "stray list at depth": lambda o: o["nodes"][Q].__setitem__("mock", [1, [[MARK]]]),
    "p": _set(("nodes", B, "forecasts", KEY[0], "p")),
    "a quantile": _set(("nodes", Q, "forecasts", KEY[0], "p50")),
    "a source": lambda o: o["nodes"][B].__setitem__("sources", ["MOCK", MARK]),
    "notes": _set(("forecaster", "notes")),
    "the restated share": _set(("scenario", "hinojosa_share")),
    "the winner": _set(("scenario", "winner")),
}


def with_constant(place: str, const: str, comma: bool = False) -> str:
    obj = answer(KEY, cell=CELL)
    PLACES[place](obj)
    text = json.dumps(obj).replace(json.dumps(MARK), const)
    return text[:-1] + ",}" if comma else text


@pytest.mark.parametrize("const", CONSTANTS)
def test_a_stray_nan_fails_where_the_repair_used_to_drop_it(const):
    """Sol r3 P2: a study answer with a stray `"mock": NaN` passed after the repair dropped the key."""
    text = json.dumps(answer())[:-1] + f', "mock": {const}}}'
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer(text, KEYS)
    assert exc.value.problems == [nonfinite(1)]


@pytest.mark.parametrize("comma", [False, True])
@pytest.mark.parametrize("const", CONSTANTS)
@pytest.mark.parametrize("place", PLACES)
def test_nan_or_infinity_fails_the_answer_at_any_depth_with_one_fixed_problem(place, const, comma):
    """In every place, as written and after the comma repair, fenced or not: one fixed, counted problem
    and nothing else, so the problem names no place and no text the model wrote."""
    text = with_constant(place, const, comma)
    for t in (text, f"```json\n{text}\n```"):
        with pytest.raises(R.ResponseError) as exc:
            R.read_answer(t, KEY, CELL)
        assert exc.value.problems == [nonfinite(1)], (place, const)


def test_the_count_covers_every_constant_and_a_repeated_key_still_shows():
    obj = answer()
    obj["mock"] = [MARK, {"a": MARK}]
    obj["forecaster"]["mock"] = MARK
    text = json.dumps(obj).replace(json.dumps(MARK), "NaN", 1).replace(json.dumps(MARK), "Infinity", 1)
    text = text.replace(json.dumps(MARK), "-Infinity")
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer(text, KEYS)
    assert exc.value.problems == [nonfinite(3)]
    twice = text.replace('"prior_context": "none"', '"prior_context": "none", "prior_context": "none"')
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer(twice, KEYS)
    assert exc.value.problems == ["the answer's JSON names a key twice in one object, 1 time(s)", nonfinite(3)]


@pytest.mark.parametrize("number", ["1e400", "-1e400", "1.5E+999"])
def test_a_number_too_large_for_a_float_reads_as_infinite_and_fails(number):
    """Sibling: a JSON number past a float's range reads as infinity, so a stray one fails as NaN does
    and no infinite value reaches the private answer record through the repair."""
    text = json.dumps(answer())[:-1] + f', "mock": {number}}}'
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer(text, KEYS)
    assert exc.value.problems == [nonfinite(1)]
    assert R.read_answer(json.dumps(answer())[:-1] + ', "mock": 1e-400}', KEYS)[1][0]["value"] == 0.0


def test_the_unrepaired_reading_and_a_dry_runs_answer_fail_too():
    text = json.dumps(answer())[:-1] + ', "mock": [NaN]}'
    with pytest.raises(R.ResponseError, match="NaN or an infinite number"):
        R.extract_json(text, repair=False)
    for const in (*CONSTANTS, "1e400"):
        dry = '```json\n{"product": %d, "prior_context": "none", "mock": {"m": [%s]}}\n```' % (dryrun.PRODUCT, const)
        assert dryrun.answer_problems(dry) == ([f"answer: {nonfinite(1)}"], None)
        dry = '{"product": %s, "prior_context": "none"}' % const
        assert dryrun.answer_problems(dry) == ([f"answer: {nonfinite(1)}"], None)
    assert dryrun.answer_problems('{"product": %d, "prior_context": "none"}' % dryrun.PRODUCT) == ([], "none")


def test_the_words_nan_and_infinity_in_text_or_keys_stay_text():
    obj = answer()
    obj["nodes"][B]["reasoning"] = "NaN Infinity -Infinity"
    obj["forecaster"]["NaN"] = None  # a stray key the repair drops, as before
    out, repairs = R.read_answer(json.dumps(obj), KEYS)
    assert out.reasoning[B] == "NaN Infinity -Infinity"
    assert [(r["key"], r["value"]) for r in repairs] == [("NaN", None)]
    for bad in ("nan", "infinity", "NAN", "+Infinity", "Infinity1"):
        with pytest.raises(R.ResponseError, match="does not parse"):
            R.read_answer(json.dumps(answer())[:-1] + f', "mock": {bad}}}', KEYS)


# ---------------------------------------------------------------------------------- E1: the winner


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        ("Rep-TX Gina Hinojosa", "hinojosa", False),  # read as the rival's party and state
        ("Elect Gina Hinojosa", "hinojosa", False),  # "elect" alone can be an imperative
        ("Gina Hinojosa (D\u2013TX)", "hinojosa", True), ("Greg Abbott (R\u2013TX)", "abbott", True),
        ("Incumbent Greg Abbott", "abbott", True),
    ],
)  # fmt: skip
def test_sols_executed_winner_wordings(winner, surname, ok):
    """Sol r3 P2 "Winner tokenization loses meaningful punctuation", each executed case, alone and in a
    whole answer at a cell the candidate wins."""
    assert R.names_winner(winner, surname) is ok
    cell = CELL if surname == "hinojosa" else 47.0
    key = (f"dem_{cell:.1f}",)
    text = json.dumps(answer(key, cell=cell, winner=winner))
    if ok:
        assert R.read_answer(text, key, cell)[0].scenario["winner"] == winner
    else:
        with pytest.raises(R.ResponseError) as exc:
            R.read_answer(text, key, cell)
        assert exc.value.problems == [f"scenario.winner: a string of {len(winner)} characters is not {surname.title()}'s surname or full name"]


HYPHENS = ("-", "\u2010", "\u2011", "\u2013")  # ASCII hyphen-minus, hyphen, non-breaking hyphen, en dash
OTHER_DASHES = ("\u2012", "\u2014", "\u2015", "\u2212", "\ufe58", "\ufe63", "\uff0d")  # figure, em, bar, minus...

# The design's table (fix run 8), row by row: (wording, Abbott's verdict, Hinojosa's), None where the row
# gives none. {d} takes each hyphen above.
TABLE = (
    ("(R{d}TX) Greg Abbott", True, None), ("Greg Abbott (R{d}TX)", True, None), ("Greg Abbott, R{d}TX", True, None),
    ("(D{d}TX) Gina Hinojosa", None, True), ("Gina Hinojosa (D{d}TX)", None, True), ("Gina Hinojosa, D{d}TX", None, True),
    ("(D{d}TX) Greg Abbott", False, None), ("Greg Abbott, D{d}TX", False, None),
    ("(R{d}TX) Gina Hinojosa", None, False), ("Gina Hinojosa, R{d}TX", None, False),
    ("Rep{d}TX Greg Abbott", True, None), ("R{d}TX Greg Abbott", True, None),
    ("Rep{d}TX Gina Hinojosa", None, False), ("Rep.{d}TX Gina Hinojosa", None, False),
    ("Rep TX Gina Hinojosa", None, True), ("Rep. Gina Hinojosa", None, True), ("State Rep. Gina Hinojosa", None, True),
    ("Dem{d}TX Gina Hinojosa", None, True), ("Dem{d}TX Greg Abbott", False, None),
    ("Elect Greg Abbott", False, None), ("Elect Gina Hinojosa", None, False),
    ("Governor{d}Elect Greg Abbott", True, None), ("Governor Elect Gina Hinojosa", None, True),
    ("Gov.{d}Elect Gina Hinojosa", None, True), ("Gov.{d}Elect Greg Abbott", True, None),
    ("Governor{d}Elect Gina Hinojosa", None, True), ("Governor Elect Greg Abbott", True, None),
    ("Incumbent Greg Abbott", True, None), ("Incumbent Governor Greg Abbott", True, None),
    ("Incumbent Gina Hinojosa", None, True), ("Incumbent Governor Gina Hinojosa", None, True),
    ("Greg Abbott (incumbent)", False, None), ("Gina Hinojosa (incumbent)", None, False),
    ("Gina Hinojosa, Governor{d}Elect", None, False), ("Greg Abbott, Governor{d}Elect", False, None),
)  # fmt: skip


@pytest.mark.parametrize("form, abbott, hinojosa", TABLE)
def test_the_winner_verdict_table(form, abbott, hinojosa):
    """Each wording of the table with every hyphen and the en dash; an em dash or any other dash in its
    place fails for both candidates."""
    for surname, ok in (("abbott", abbott), ("hinojosa", hinojosa)):
        if ok is None:
            continue
        for d in HYPHENS:
            assert R.names_winner(form.format(d=d), surname) is ok, (form, d, surname)
        if "{d}" in form:
            for d in OTHER_DASHES:
                assert not R.names_winner(form.format(d=d), surname), (form, d, surname)


def spellings(cand: str) -> list[str]:
    """Every spelling of each word of the candidate's party, as tests/test_r3_response.py writes them."""
    out = []
    for word in R.PARTY[cand]:
        out += [word.upper()] if len(word) == 1 or word == "gop" else [word.title()]
        out += [word.title() + "."] if len(word) == 3 and word != "gop" else []
    return out


# Wordings with a party label joined to the state by a dash, or with "elect" or "incumbent": (form, verdict
# with the candidate's own label, with the rival's). {w} takes every spelling of a party word, {d} every dash
# between a label and the state, with and without spaces around it. No form puts a party word before the name
# outside parentheses without the state, the seat's place, which tests/test_r3_response.py covers.
DASHED = (
    ("({w}{d}TX) {name}", True, False), ("{name} ({w}{d}TX)", True, False), ("{name}, {w}{d}TX", True, False),
    ("{name} {w}{d}TX", True, False), ("{w}{d}TX {name}", True, False), ("{w}{d}Texas {name}", True, False),
    ("{w}{d}TX Gov. {name}", True, False), ("Gov. {w}{d}TX {name}", True, False),
    ("Incumbent {w}{d}TX {name}", True, False), ("Governor Elect {name} ({w}{d}TX)", True, False),
    ("Gov.{d}Elect {name} ({w})", True, False), ("Incumbent Governor {name}, {w}", True, False),
    ("({w}) Incumbent {name}", True, False), ("Elect {name} ({w})", False, False), ("({w}) Elect {name}", False, False),
    ("Governor ({w}) Elect {name}", False, False), ("Representative{d}Elect {name}", False, False),
    ("Elect Governor {name}", False, False), ("{name} ({w}), Incumbent", False, False),
    ("{name} Incumbent", False, False), ("{name}, Governor Elect", False, False),
    ("{w}{d}TX{d}TX {name}", True, False), ("{w}{d}TX {w}{d}TX {name}", False, False),
)  # fmt: skip
JOINS = (*HYPHENS, " - ", " \u2013 ", "--", ".-")


@pytest.mark.parametrize("form, own, rival", DASHED)
def test_the_new_wordings_get_one_verdict_for_both_candidates(form, own, rival):
    """Each wording, written for either candidate with every spelling of that candidate's party or the
    rival's, and every hyphen or en dash: one verdict for both candidates, the rule's. The same wording
    with any other dash fails for both."""
    wrong = []
    for cand, (side, want) in itertools.product(RIVAL, (("own", own), ("rival", rival))):
        party = cand if side == "own" else RIVAL[cand]
        for w, d in itertools.product(spellings(party), JOINS):
            if d == ".-" and w.endswith("."):
                continue
            text = form.format(w=w, d=d, name=NAME[cand])
            if R.names_winner(text, cand) is not want:
                wrong.append((cand, text, want))
            if "{d}" in form:
                for other in OTHER_DASHES:
                    if R.names_winner(form.format(w=w, d=other, name=NAME[cand]), cand):
                        wrong.append((cand, form.format(w=w, d=other, name=NAME[cand]), False))
    assert not wrong, (len(wrong), wrong[:20])


def test_the_seat_stays_a_title_only_without_a_dash_to_the_state():
    """"Rep" or "Rep." before Hinojosa's name, outside parentheses, is still her seat when no dash joins it
    to the state, as "Dem" or "Dem." before Abbott's name still fails; joined to the state, both read as the
    rival's label and fail alike."""
    for rep in ("Rep", "Rep."):
        for text in (f"{rep} Gina Hinojosa", f"{rep} TX Gina Hinojosa", f"Texas {rep} Gina Hinojosa", f"Gov. {rep} Gina Hinojosa (D-TX)"):
            assert R.names_winner(text, "hinojosa"), text
        for d in JOINS:
            if d == ".-" and rep.endswith("."):
                continue
            assert not R.names_winner(f"{rep}{d}TX Gina Hinojosa", "hinojosa")
            assert not R.names_winner(f"Gov. {rep}{d}TX Gina Hinojosa (D)", "hinojosa")
            assert not R.names_winner(f"Dem{d}TX Greg Abbott", "abbott")
    assert not R.names_winner("Dem. Greg Abbott", "abbott") and not R.names_winner("Dem TX Greg Abbott", "abbott")


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        ("Gov.-TX Greg Abbott", "abbott", True), ("Gov.-TX Gina Hinojosa", "hinojosa", True),
        ("Greg Abbott-TX", "abbott", False), ("Gina Hinojosa\u2013TX", "hinojosa", False),
        ("Greg Abbott - TX", "abbott", False), ("Gina Hinojosa - Texas", "hinojosa", False),
        ("R-TXmr Greg Abbott", "abbott", False), ("D-TXmr Gina Hinojosa", "hinojosa", False),
        ("R-Texan Greg Abbott", "abbott", False), ("D-Texan Gina Hinojosa", "hinojosa", False),
        ("Hinojosa\u2013Abbott", "hinojosa", False), ("Abbott\u2010Hinojosa", "abbott", False),
    ],
)  # fmt: skip
def test_a_dash_to_the_state_makes_a_label_only_of_a_party_word(winner, surname, ok):
    """Sibling: a title joined to the state by a dash stays a title and the state, as before; the state
    joined to the name is still the state alone after it; and a dash joins only the whole state word."""
    assert R.names_winner(winner, surname) is ok

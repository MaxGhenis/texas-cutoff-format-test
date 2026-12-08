"""Fix run 8, wave 2 checks of the winner rule (response-b). A party word and the state that a run of plain
punctuation and spaces holding a dash joins, in either order and in or out of parentheses, make a party label:
the candidate's own passes as a label, the rival's fails, the same for both candidates. "Elect" is a title only
right after "Gov." or "Governor". "Rep" before Hinojosa's name reads as her seat, and gets the verdict the
wording gets without it, everywhere but the two places `names_winner` names. Every answer here is MOCK text."""

from __future__ import annotations

import itertools
import json

import pytest

from cutoff import response as R
from cutoff.jump import BINARY, QUESTIONS

RIVAL = {"hinojosa": "abbott", "abbott": "hinojosa"}
NAME = {"hinojosa": "Gina Hinojosa", "abbott": "Greg Abbott"}
CELL = {"hinojosa": 53.0, "abbott": 47.0}


def answer(cand: str, winner: str) -> tuple[str, tuple[str, ...], float]:
    """A MOCK answer of an isolated context at a cell the candidate wins, naming `winner`."""
    cell = CELL[cand]
    key = (f"dem_{cell:.1f}",)
    nodes = {}
    for question in QUESTIONS:
        if question in BINARY:
            fc = {k: {"p": 0.4} for k in key}
        else:
            fc = {k: dict(zip(R.QUANTILE_KEYS, (44.0, 47.0, 49.0, 51.0, 54.0))) for k in key}
        nodes[question] = {"forecasts": fc, "reasoning": "MOCK"}
    obj = {"forecaster": {"prior_context": "none"}, "nodes": nodes, "scenario": {"hinojosa_share": cell, "winner": winner}}
    return json.dumps(obj), key, cell


def spellings(cand: str) -> list[str]:
    """Every spelling of each word of the candidate's party: "D", "Dem", "Dem.", "Democrat", "Democratic";
    "R", "Rep", "Rep.", "GOP", "Republican"."""
    out = []
    for word in R.PARTY[cand]:
        out += [word.upper()] if len(word) == 1 or word == "gop" else [word.title()]
        out += [word.title() + "."] if len(word) == 3 and word != "gop" else []
    return out


# ------------------------------------------------------------------- item 1: the dash join, either order


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        # The verifier's executed wordings: punctuation beside the dash no longer hides the join.
        ("Rep,-TX Gina Hinojosa", "hinojosa", False), ("Rep..-TX Gina Hinojosa", "hinojosa", False),
        ("Rep'-TX Gina Hinojosa", "hinojosa", False), ("Rep-.TX Gina Hinojosa", "hinojosa", False),
        ("Rep-,TX Gina Hinojosa", "hinojosa", False), ("Rep. .-TX Gina Hinojosa", "hinojosa", False),
        # The state first: the ruling's four examples, and the en dash.
        ("TX-R Greg Abbott", "abbott", True), ("TX-Rep Gina Hinojosa", "hinojosa", False),
        ("TX-Dem Greg Abbott", "abbott", False), ("TX-D Gina Hinojosa", "hinojosa", True),
        ("Texas–R Greg Abbott", "abbott", True), ("TX-Rep. Gina Hinojosa", "hinojosa", False),
        ("Texas–Rep Gina Hinojosa", "hinojosa", False),
    ],
)  # fmt: skip
def test_the_rulings_dash_joins(winner, surname, ok):
    """Each wording alone, and in a whole answer at a cell the candidate wins."""
    assert R.names_winner(winner, surname) is ok
    text, key, cell = answer(surname, winner)
    if ok:
        assert R.read_answer(text, key, cell)[0].scenario["winner"] == winner
    else:
        with pytest.raises(R.ResponseError) as exc:
            R.read_answer(text, key, cell)
        assert exc.value.problems == [f"scenario.winner: a string of {len(winner)} characters is not {surname.title()}'s surname or full name"]


# Runs of plain punctuation and spaces that hold a dash. "." and "," stand on either side of it.
JOINS = ("-", "--", " - ", ",-", "..-", "'-", "-.", "-,", ". .-", ", - ", "–", " ‐ ", "‑.")
# Runs that hold no dash join nothing.
NO_JOINS = (" ", ", ", ". ", ".,", " ' ")
# Where a joined pair stands: {j} is the pair, in either order.
PLACES = (
    "{j} {name}", "Gov. {j} {name}", "{j} Gov. {name}", "Incumbent {j} {name}", "{name}, {j}", "{name} {j}",
    "({j}) {name}", "{name} ({j})", "Governor Elect {name} ({j})",
)  # fmt: skip


def pairs(word: str, sep: str) -> list[str]:
    """The party word and the state joined by `sep`, in either order, with both spellings of the state."""
    return [p for state in ("TX", "Texas") for p in (f"{word}{sep}{state}", f"{state}{sep}{word}")]


@pytest.mark.parametrize("place", PLACES)
def test_a_dash_joined_pair_is_a_label_in_either_order_for_both_candidates(place):
    """Every spelling of the candidate's own party and the rival's, joined to the state by every run above in
    either order, in every place: the own label passes and the rival's fails, for both candidates, so "Rep"
    joined to the state is the rival's label for Hinojosa, as "Dem" is for Abbott."""
    wrong = []
    for cand, side in itertools.product(RIVAL, ("own", "rival")):
        party = cand if side == "own" else RIVAL[cand]
        for word, sep in itertools.product(spellings(party), JOINS):
            for j in pairs(word, sep):
                text = place.format(j=j, name=NAME[cand])
                if R.names_winner(text, cand) is not (side == "own"):
                    wrong.append((cand, text, side == "own"))
    assert not wrong, (len(wrong), wrong[:20])


def test_without_a_dash_nothing_joins():
    """With no dash in the run, the party word and the state stay two words: "Rep TX Gina Hinojosa" is her
    seat and the state, and "TX Rep Gina Hinojosa" too; "Dem TX Greg Abbott" still fails as the rival's
    label. In parentheses the state may follow the label with no dash, and may not stand before it."""
    for sep in NO_JOINS:
        for text in (f"Rep{sep}TX Gina Hinojosa", f"TX{sep}Rep Gina Hinojosa", f"Texas{sep}Rep. Gina Hinojosa"):
            assert R.names_winner(text, "hinojosa"), text
        for text in (f"Dem{sep}TX Greg Abbott", f"TX{sep}Dem Greg Abbott"):
            assert not R.names_winner(text, "abbott"), text
        for cand in RIVAL:
            own = R.PARTY[cand][0].upper()
            assert R.names_winner(f"{NAME[cand]} ({own}{sep}TX)", cand)
            assert not R.names_winner(f"{NAME[cand]} (TX{sep}{own})", cand)
    # After the name the state may follow a label outside parentheses with no dash, never stand before it.
    assert R.names_winner("Greg Abbott, R TX", "abbott") and not R.names_winner("Greg Abbott, TX R", "abbott")


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        # A state joined on both sides joins both party words: each is a label.
        ("Dem-TX-Rep Gina Hinojosa", "hinojosa", False), ("Rep-TX-Dem Gina Hinojosa", "hinojosa", False),
        ("Rep-TX-Dem Greg Abbott", "abbott", False), ("Dem-TX-Rep Greg Abbott", "abbott", False),
        ("D-TX-D Gina Hinojosa", "hinojosa", False), ("R-TX-R Greg Abbott", "abbott", False),
        ("Gina Hinojosa, D-TX-Rep", "hinojosa", False), ("Greg Abbott, R-TX-Dem", "abbott", False),
        # A second state that no party word joins stays the state.
        ("D-TX-TX Gina Hinojosa", "hinojosa", True), ("TX-TX-R Greg Abbott", "abbott", True),
        ("TX-D TX Gina Hinojosa", "hinojosa", True), ("Texas TX-R Greg Abbott", "abbott", True),
        # In parentheses one label only, with the state on one side.
        ("Gina Hinojosa (TX-D-TX)", "hinojosa", False), ("Greg Abbott (TX-R-TX)", "abbott", False),
        ("(TX-D-R) Gina Hinojosa", "hinojosa", False), ("(TX-TX) Greg Abbott", "abbott", False),
        ("Gina Hinojosa (Gov.-TX)", "hinojosa", False), ("(Governor) Greg Abbott", "abbott", False),
        ("(TX-Gov.) Gina Hinojosa", "hinojosa", False),
        # A title or a name joined to the state is not a label, as before.
        ("TX-Gov. Greg Abbott", "abbott", True), ("Texas-Governor Gina Hinojosa", "hinojosa", True),
        ("Gina Hinojosa-TX", "hinojosa", False), ("TX-Greg Abbott", "abbott", True),
        ("Greg Abbott TX-", "abbott", False), ("Gina Hinojosa, TX-", "hinojosa", False),
        # The whole state word only.
        ("TXR Greg Abbott", "abbott", False), ("TX-Republic Greg Abbott", "abbott", False),
        ("Texan-D Gina Hinojosa", "hinojosa", False),
    ],
)  # fmt: skip
def test_chains_and_non_party_words_beside_the_state(winner, surname, ok):
    """Sibling: a state joined on both sides, a second state, and words that are not party words."""
    assert R.names_winner(winner, surname) is ok


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        ("TX-REP Gina Hinojosa", "hinojosa", False), ("tx-rep gina hinojosa", "hinojosa", False),
        ("TEXAS-Rep. GINA HINOJOSA", "hinojosa", False), ("REP,-TX GINA HINOJOSA", "hinojosa", False),
        ("tx-r greg abbott", "abbott", True), ("TEXAS-DEM GREG ABBOTT", "abbott", False),
        ("TX - Rep Gina Hinojosa", "hinojosa", False), ("Rep -.TX Gina Hinojosa", "hinojosa", False),
        ("TX - D Gina Hinojosa", "hinojosa", True), ("Texas　-R Greg Abbott", "abbott", True),
        ("TX—Rep Gina Hinojosa", "hinojosa", False), ("TX—D Gina Hinojosa", "hinojosa", False),
    ],
)  # fmt: skip
def test_case_and_unicode_spaces_do_not_hide_a_join(winner, surname, ok):
    """Sibling (case alias): any letter case, and any Unicode space in the run, join as ASCII does; an em
    dash still fails the text."""
    assert R.names_winner(winner, surname) is ok


# ------------------------------------------------------------------- item 2: "Elect" stays narrow


@pytest.mark.parametrize(
    "form, ok",
    [
        ("Representative-Elect {name}", False), ("State Representative-Elect {name}", False),
        ("Rep.-Elect {name}", False), ("Gov. Rep. Elect {name}", False), ("Governor Rep Elect {name}", False),
        ("Elect {name}", False), ("Elect Governor {name}", False), ("TX-Elect {name}", False),
        ("Incumbent Elect {name}", False), ("State Elect {name}", False),
        ("Gov. Elect {name}", True), ("Governor-Elect {name}", True), ("Gov.-Elect {name}", True),
        ("Texas Governor Elect {name}", True), ("Incumbent Gov.-Elect {name}", True),
    ],
)  # fmt: skip
def test_elect_is_a_title_only_right_after_gov_or_governor(form, ok):
    """"Elect" right after any other word, or alone, fails for both candidates."""
    for cand in RIVAL:
        assert R.names_winner(form.format(name=NAME[cand]), cand) is ok, (form, cand)


# ------------------------------------------------------------------- item 3: where the seat reads as a title

VOCAB = (
    "Gov.", "Governor", "Elect", "TX", "Texas", "D", "Dem.", "R", "GOP", "(D)", "(D-TX)", "(R)", "State",
    "Incumbent", "Mr.", "Representative",
)  # fmt: skip
SEPS = (" ", "-", ", ", " - ", ".-", "-.")
SUFFIXES = ("", " (D)", ", D-TX", ", TX-D", ", Rep.")


def seat_wordings():
    """(the wording with "Rep" or "Rep." before Hinojosa's name, the wording without it, the word before it,
    the run before it, the word after it, the run after it)."""
    for left, right in itertools.product((None, *VOCAB), repeat=2):
        for lsep, rsep in itertools.product(SEPS if left else ("",), SEPS if right else (" ",)):
            for rep, first, suffix in itertools.product(("Rep", "Rep."), ("Gina ", ""), SUFFIXES):
                head = (left or "") + lsep
                tail = (right + " " if right else "") + first + "Hinojosa" + suffix
                with_seat = head + rep + rsep + tail
                without = (head + rsep + tail).strip()
                yield with_seat, without, left, lsep, right, rsep


def joined_to_the_state(left, lsep, right, rsep) -> bool:
    return (left in ("TX", "Texas") and "-" in lsep) or (right in ("TX", "Texas") and "-" in rsep)


def between_gov_and_elect(left, right) -> bool:
    return left in ("Gov.", "Governor") and right == "Elect"


def test_the_seat_reads_as_it_would_without_that_word_except_where_the_docstring_says():
    """`names_winner`'s docstring: "Rep" or "Rep." before Hinojosa's name, outside parentheses and ahead of
    "Gina", gets the verdict the wording gets without it, unless a dash joins it to the state, on either side,
    where it is the rival's label and fails, or it stands between "Gov." or "Governor" and "Elect", where
    "Elect" no longer follows the office and the wording fails. Both exceptions bite."""
    wrong, differ = [], {"joined": 0, "elect": 0}
    for with_seat, without, left, lsep, right, rsep in seat_wordings():
        got = R.names_winner(with_seat, "hinojosa")
        if joined_to_the_state(left, lsep, right, rsep):
            differ["joined"] += got is not R.names_winner(without, "hinojosa")
            if got:
                wrong.append((with_seat, False))
        elif between_gov_and_elect(left, right):
            differ["elect"] += got is not R.names_winner(without, "hinojosa")
            if got:
                wrong.append((with_seat, False))
        elif got is not R.names_winner(without, "hinojosa"):
            wrong.append((with_seat, without))
    assert not wrong, (len(wrong), wrong[:20])
    assert differ["joined"] and differ["elect"], differ
    for text in ("TX-Rep Gina Hinojosa", "Rep,-TX Gina Hinojosa", "Gov. Rep. Elect Gina Hinojosa"):
        assert not R.names_winner(text, "hinojosa"), text
    for text in ("Rep TX Gina Hinojosa", "Gov.-Elect Rep. Gina Hinojosa", "Rep. Gov. Elect Gina Hinojosa"):
        assert R.names_winner(text, "hinojosa"), text


def test_the_docstring_names_both_places_the_seat_does_not_read_as_a_title():
    doc = " ".join(R.names_winner.__doc__.split())
    assert "joined to the state by a dash, on either side" in doc
    assert 'between "Gov." or "Governor" and "Elect"' in doc

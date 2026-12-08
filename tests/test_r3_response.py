"""Round-3 checks of the answer reader. The winner rule gives both candidates the same verdict for every
counterpart wording, apart from one named form, and each of its parts has a test that fails without it.
Brackets inside strings do not count toward the nesting limit, and the unrepaired reading refuses a
repeated key. Every answer here is MOCK text."""

from __future__ import annotations

import itertools
import json
import re

import pytest

from cutoff import response as R
from cutoff.jump import BINARY, CELLS, KEYS, QUESTIONS

RIVAL = {"hinojosa": "abbott", "abbott": "hinojosa"}


def answer(keys=KEYS, cell=None, reasoning="MOCK", winner=None) -> dict:
    """A MOCK answer that passes, for a grid context or (with `cell`) an isolated one."""
    nodes = {}
    for question in QUESTIONS:
        if question in BINARY:
            fc = {k: {"p": 0.4} for k in keys}
        else:
            fc = {k: dict(zip(R.QUANTILE_KEYS, (44.0, 47.0, 49.0, 51.0, 54.0))) for k in keys}
        nodes[question] = {"forecasts": fc, "reasoning": reasoning}
    obj = {"forecaster": {"prior_context": "none"}, "nodes": nodes}
    if cell is not None:
        obj["scenario"] = {"hinojosa_share": cell, "winner": winner or R.expected_winner(cell).title()}
    return obj


# ------------------------------------------------------------------------------- the winner rule


def spellings(word: str) -> tuple[str, ...]:
    """How a party word is written: "D", "Dem", "Dem.", "Democrat", "R", "Rep", "Rep.", "GOP"."""
    if len(word) == 1 or word == "gop":
        return (word.upper(),)
    if len(word) == 3:
        return (word.title(), word.title() + ".")
    return (word.title(),)


def labels(cand: str) -> list[tuple[str, str]]:
    """(party word, spelling) for every word of the candidate's party."""
    return [(word, s) for word in R.PARTY[cand] for s in spellings(word)]


# The titles both candidates share, and the state. "Rep." is not among them: outside parentheses it is
# Hinojosa's seat and Abbott's party label, so it enters the forms below as a label.
SHARED_TITLES = (
    "Gov.", "Governor", "Gov.-elect", "Governor-elect", "State", "Representative", "State Representative",
    "Mr.", "Ms.", "Mrs.", "Dr.", "Texas", "TX", "Texas Gov.", "Incumbent",
)  # fmt: skip
SIDES = ("own", "rival")
# A label before the name: (whose, in parentheses, the state after it).
BEFORE = (None, *itertools.product(SIDES, (False, True), ("", "-TX")))
# What follows the name: a label (whose, in parentheses, separator, the state after it), the state alone,
# or the own label in parentheses with the state after them.
AFTER = (
    None,
    *(("label", side, True, " ", state) for side in SIDES for state in ("", "-TX")),
    *(("label", side, False, sep, state) for side in SIDES for sep in (", ", " ") for state in ("", "-TX")),
    ("state", ", Texas"), ("state", " TX"), ("label, state",),
)  # fmt: skip


def seat(cand: str, side: str, paren: bool, word: str, state: str = "") -> bool:
    """Class (c), the one wording whose verdict differs between counterparts: outside parentheses, "Rep" or
    "Rep." before Hinojosa's name is her seat, a title, while its counterpart, "Dem" or "Dem." before
    Abbott's name, is the rival's label. Joined to the state by a dash ("Rep.-TX"), it is the rival's label
    for her too (fix run 8)."""
    return cand == "hinojosa" and side == "rival" and not paren and not state and word == "rep"


def skeletons():
    """Every form: a label before the name, before or after a title; a title or the state; the own or the
    rival's first name; and what follows the name."""
    for before, title, first, after in itertools.product(BEFORE, (None, *SHARED_TITLES), (None, "own", "rival"), AFTER):
        for order in ("label first", "title first") if before and title else ("label first",):
            yield before, order, title, first, after


def _label(spelling: str, paren: bool, state: str) -> str:
    return f"({spelling}{state})" if paren else spelling + state


def instances(form, cand: str):
    """(text, whether it holds the seat) for every party word and first name that fills `form`."""
    before, order, title, first, after = form
    party = {"own": labels(cand), "rival": labels(RIVAL[cand])}
    if before is None:
        befores = [("", False)]
    else:
        side, paren, state = before
        befores = [(_label(s, paren, state), seat(cand, side, paren, word, state)) for word, s in party[side]]
    names = {None: (), "own": R.FIRST_NAMES[cand], "rival": R.FIRST_NAMES[RIVAL[cand]]}[first]
    firsts = [n.title() + " " for n in names] if first else [""]
    if after is None:
        afters = [""]
    elif after[0] == "label":
        _, side, paren, sep, state = after
        afters = [sep + _label(s, paren, state) for _, s in party[side]]
    elif after[0] == "state":
        afters = [after[1]]
    else:
        afters = [f" ({s}), Texas" for _, s in party["own"]]
    for (label, is_seat), given, tail in itertools.product(befores, firsts, afters):
        head = " ".join(p for p in ((label, title) if order == "label first" else (title, label)) if p)
        yield (head + " " if head else "") + given + cand.title() + tail, is_seat


def expected(form) -> bool:
    """The rule, read from the form: no rival first name; before the name, titles, the state and at most
    the own label; after it, nothing or the own label, with the state right after the label outside
    parentheses."""
    before, _, _, first, after = form
    own_before = before is None or before[0] == "own"
    return first != "rival" and own_before and (after is None or after[:2] == ("label", "own"))


def test_the_shared_titles_cover_every_title_and_the_state():
    words = {w for t in SHARED_TITLES for w in re.findall(r"[a-z]+", t.lower())}
    assert words == (set(R.TITLES) - {"rep"}) | set(R.STATE)
    assert {w for c in RIVAL for w, _ in labels(c)} == set(R.PARTY["hinojosa"]) | set(R.PARTY["abbott"])


def test_counterpart_winner_forms_get_one_verdict_apart_from_the_seat():
    """Every party word of each candidate, before and after the name, in and out of parentheses, with and
    without each title and the state, for both candidates with their own party and the rival's: each form
    gets one verdict for both, the rule's. The one exception is the seat (`seat`), which reads as the title
    it is, so its verdict is the form's without that word."""
    wrong, seats, verdicts = [], set(), {}
    for form in skeletons():
        want, as_title = expected(form), expected((None, *form[1:]))
        for cand in RIVAL:
            for text, is_seat in instances(form, cand):
                got = R.names_winner(text, cand)
                if is_seat:
                    seats.add(text)
                else:
                    verdicts.setdefault(form, set()).add(got)
                if got is not (as_title if is_seat else want):
                    wrong.append((cand, text, as_title if is_seat else want))
    assert not wrong, (len(wrong), wrong[:20])
    assert all(len(v) == 1 for v in verdicts.values())
    assert len(verdicts) == 12_672  # every form: none holds only seat wordings
    # The seat wordings are Hinojosa's with "Rep" or "Rep." before her name, outside parentheses and not joined
    # to the state by a dash, and no others.
    assert {"Rep. Gina Hinojosa", "Rep Hinojosa", "Gov. Rep. Gina Hinojosa (D)", "Incumbent Rep. Hinojosa"} <= seats
    assert all("Hinojosa" in t and re.search(r"(^|\s)Rep\.?\s.*Hinojosa", t) for t in seats)
    assert not seats & {"Rep.-TX Gina Hinojosa", "Gov. Rep.-TX Gina Hinojosa (D)"}
    assert not R.names_winner("Gov. Rep.-TX Gina Hinojosa (D)", "hinojosa")
    assert R.names_winner("Rep. Gina Hinojosa", "hinojosa") and not R.names_winner("Dem. Greg Abbott", "abbott")


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        # (a) Abbott's own party word is his label wherever it stands.
        ("Greg Abbott, Rep.", "abbott", True), ("Gina Hinojosa, Dem.", "hinojosa", True),
        ("Abbott Rep", "abbott", True), ("Hinojosa Dem", "hinojosa", True),
        ("Greg Abbott, Rep.-TX", "abbott", True), ("Gina Hinojosa, Dem.-TX", "hinojosa", True),
        ("Rep. Greg Abbott", "abbott", True), ("Dem. Gina Hinojosa", "hinojosa", True),
        ("Rep. Greg Abbott (R)", "abbott", True), ("Dem. Gina Hinojosa (D)", "hinojosa", True),
        ("Rep. Republican Greg Abbott", "abbott", False), ("Dem. Democratic Gina Hinojosa", "hinojosa", False),
        ("(R) Rep. Greg Abbott", "abbott", False), ("(D) Dem. Gina Hinojosa", "hinojosa", False),
        ("Republican State Rep. Greg Abbott", "abbott", False),
        ("Democratic State Dem. Gina Hinojosa", "hinojosa", False),
        # (b) For Hinojosa "Rep." outside parentheses is her seat: before her name only.
        ("Rep. Gina Hinojosa", "hinojosa", True), ("State Rep. Gina Hinojosa", "hinojosa", True),
        ("Democratic State Rep. Gina Hinojosa", "hinojosa", True), ("Rep. Gina Hinojosa (D)", "hinojosa", True),
        ("Gina Hinojosa, Rep.", "hinojosa", False), ("Gina Hinojosa Rep", "hinojosa", False),
        ("(Rep.) Gina Hinojosa", "hinojosa", False), ("Gina Hinojosa (Rep.)", "hinojosa", False),
        ("Greg Abbott, Dem.", "abbott", False), ("(Dem.) Greg Abbott", "abbott", False),
        # (c) The one difference: "Dem." before Abbott's name is no office.
        ("Dem. Greg Abbott", "abbott", False), ("State Dem. Greg Abbott", "abbott", False),
    ],
)  # fmt: skip
def test_the_own_party_word_is_a_label_wherever_it_stands(winner, surname, ok):
    assert R.names_winner(winner, surname) is ok


@pytest.mark.parametrize("cell", CELLS)
def test_the_own_label_after_the_name_counts_in_a_whole_answer(cell):
    """An answer naming "Greg Abbott, Rep." failed at every cell Abbott wins, while one naming "Gina
    Hinojosa, Dem." passed at hers."""
    key = (KEYS[CELLS.index(cell)],)
    winner = "Greg Abbott, Rep." if cell < 50 else "Gina Hinojosa, Dem."
    out, repairs = R.read_answer(json.dumps(answer(key, cell=cell, winner=winner)), key, cell)
    assert out.scenario["winner"] == winner and repairs == []


def marks(cand: str, side: str = "own") -> list[tuple[str, bool]]:
    """(text, whether it is the seat) for every way to write a label of the candidate's own party or the
    rival's: each party word, outside parentheses, in them, and in them with the state."""
    party = labels(cand if side == "own" else RIVAL[cand])
    return [
        (text, seat(cand, side, paren, word))
        for word, s in party
        for text, paren in ((s, False), (f"({s})", True), (f"({s}-TX)", True))
    ]


def own_marks(cand: str) -> list[str]:
    """Every way to write the candidate's own label: each party word, in and out of parentheses."""
    return [text for text, _ in marks(cand)]


@pytest.mark.parametrize("cand", RIVAL)
def test_at_most_one_own_label_stands_before_the_name(cand):
    """Two own labels before the name fail: "Rep. Republican Greg Abbott" like "Dem. Democratic Gina
    Hinojosa"."""
    name = f"{R.FIRST_NAMES[cand][0].title()} {cand.title()}"
    own = own_marks(cand)
    two = [f"{a} {mid}{b} {name}" for a, b in itertools.product(own, repeat=2) for mid in ("", "Gov. ", "Texas ")]
    assert not [t for t in two if R.names_winner(t, cand)]
    one = [f"{mid}{a} {name}" for a in own for mid in ("", "Gov. ", "Texas ")] + [f"{a} Gov. {name}" for a in own]
    assert all(R.names_winner(t, cand) for t in one)


@pytest.mark.parametrize("gap", ["", "Gov. ", "State "])
def test_two_party_words_before_the_name_fail_for_both_apart_from_the_seat(gap):
    """Two party words before the name, each the candidate's own or the rival's, in or out of parentheses:
    two own labels fail and any rival's label fails, for both candidates. The seat is the one exception: it
    reads as a title, so "(D) Rep. Gina Hinojosa" passes while "(R) Rep. Greg Abbott", two own labels, fails
    like "(D) Dem. Gina Hinojosa", and "(R) Dem. Greg Abbott" fails for the rival's label."""
    wrong, passed = [], set()
    for cand in RIVAL:
        name = f"{R.FIRST_NAMES[cand][0].title()} {cand.title()}"
        for sides in itertools.product(SIDES, repeat=2):
            for (a, seat_a), (b, seat_b) in itertools.product(marks(cand, sides[0]), marks(cand, sides[1])):
                text = f"{a} {gap}{b} {name}"
                # With the seat read as a title, what is left must be at most one label, the own one.
                rest = [side for side, is_seat in zip(sides, (seat_a, seat_b)) if not is_seat]
                want = (seat_a or seat_b) and "rival" not in rest
                if R.names_winner(text, cand) is not want:
                    wrong.append((cand, text, want))
                if want:
                    passed.add(text)
    assert not wrong, (len(wrong), wrong[:20])
    assert all("Hinojosa" in t and re.search(r"(^|\s)Rep\.?\s", t) for t in passed)
    for text in (f"(D) {gap}Rep. Gina Hinojosa", f"Rep. {gap}Democratic Gina Hinojosa", f"Rep {gap}Rep. Gina Hinojosa"):
        assert text in passed, text
    for text, cand in (
        (f"(R) {gap}Rep. Greg Abbott", "abbott"), (f"(D) {gap}Dem. Gina Hinojosa", "hinojosa"),
        (f"(R) {gap}Dem. Greg Abbott", "abbott"), (f"Dem {gap}Dem. Greg Abbott", "abbott"),
        (f"(Rep.) {gap}Rep. Gina Hinojosa", "hinojosa"), (f"GOP {gap}Rep. Gina Hinojosa", "hinojosa"),
    ):  # fmt: skip
        assert not R.names_winner(text, cand), text


@pytest.mark.parametrize("cand", RIVAL)
def test_at_most_one_own_label_stands_after_the_name(cand):
    name = f"{R.FIRST_NAMES[cand][0].title()} {cand.title()}"
    own = own_marks(cand)
    two = [f"{name}{sep}{a}{sep}{b}" for a, b in itertools.product(own, repeat=2) for sep in (" ", ", ")]
    assert not [t for t in two if R.names_winner(t, cand)]
    assert all(R.names_winner(f"{name}{sep}{a}", cand) for a in own for sep in (" ", ", "))


# Forms that name no winner for either candidate: negations, the rival's names, labels that contradict
# each other inside parentheses, a second word in them, the state alone after the name or after a label in
# parentheses, a second label in parentheses, a first name anywhere but right before the surname, and
# parentheses that do not pair or hold nothing. {p} is the candidate's own label, {P} the rival's.
NEVER = (
    "{first} {name} ({p} lost)", "{first} {name} ({p}, not winner)", "{first} {name} ({p} {rival})",
    "{name} ({p} {rfirst})", "{first} {name} ({p}-{P})", "({p}-{P}) {first} {name}", "{first} {name} ({p} {P})",
    "{first} {name} ({p} {p})", "{first} {name} ({p}-TX-{P})", "({p} {rival}) {name}", "{first} {name} ({p}-Austin)",
    "{rfirst} {name}", "{rfirst} {name} ({p})", "Gov. {rfirst} {name}", "{p} {rfirst} {name}",
    "not {name}", "Not {first} {name} ({p})", "{name} did not win", "{first} {name} ({p}) lost",
    "{name} ({p}), not {rival}", "{first} {name}, {rival}", "{first} {name} ({p}) TX", "{first} {name} ({p}), Texas",
    "{first} {name}, Texas", "{first} {name} TX", "{first} {name} ({p}) ({p})", "({p}) ({p}) {first} {name}",
    "{first} Gov. {name}", "{first} ({p}) {name}", "{first} {first} {name}", "{name} {first}", "{name}, {first}",
    "{first} {name} ({p}", "{first} {name} {p})", "({p} {first} {name}", "{first} {name} (({p}))", "{first} {name} ()",
)  # fmt: skip


@pytest.mark.parametrize("form", NEVER)
def test_negations_rival_names_and_contradicting_labels_fail_for_both(form):
    wrong = []
    for cand, rival in RIVAL.items():
        for (_, p), (_, big_p), first, rfirst in itertools.product(
            labels(cand), labels(rival), R.FIRST_NAMES[cand], R.FIRST_NAMES[rival]
        ):
            text = form.format(
                name=cand.title(), rival=rival.title(), first=first.title(), rfirst=rfirst.title(), p=p, P=big_p
            )
            if R.names_winner(text, cand):
                wrong.append((cand, text))
    assert not wrong, wrong[:20]


# ------------------------------------------------------------------------------- the nesting limit


def test_brackets_inside_text_do_not_count_toward_the_nesting_limit():
    """Forty "[" and forty "{" in a reasoning text nest nothing."""
    text = "MOCK " + "[" * 40 + "{" * 40
    out, repairs = R.read_answer(json.dumps(answer(reasoning=text)), KEYS)
    assert repairs == [] and out.reasoning[QUESTIONS[0]] == text
    assert R._depth(json.dumps(answer(reasoning=text))) == 5


def test_an_escaped_quote_keeps_the_text_open():
    """After \\" the string goes on, so the brackets after it are text and nest nothing."""
    for text in ('MOCK " ' + "[" * 40, 'MOCK "quoted" ' + "[" * 40 + "{" * 40, 'MOCK \\" ' + "{" * 40):
        raw = json.dumps(answer(reasoning=text))
        assert '\\" ' in raw and R._depth(raw) == 5
        out, repairs = R.read_answer(raw, KEYS)
        assert repairs == [] and out.reasoning[QUESTIONS[0]] == text


def test_closing_brackets_in_text_cannot_hide_real_nesting():
    """Closing brackets after an escaped quote are text too, so they take nothing off the count of the real
    nesting that follows; and an escaped backslash escapes nothing after it, so the quote behind it closes
    the text."""
    hidden = json.dumps(answer(reasoning='MOCK "' + "]" * 40))
    deep = hidden[:-1] + ', "comment": ' + "[" * R.MAX_DEPTH + "]" * R.MAX_DEPTH + "}"
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.read_answer(deep, KEYS)
    backslash = json.dumps(answer(reasoning="MOCK \\"))  # an escaped backslash, then the closing quote
    assert R._depth(backslash[:-1] + ', "comment": ' + "[" * 40 + "]" * 40 + "}") == 41


@pytest.mark.parametrize("nest", ["[", '{"k": '])
def test_real_nesting_past_the_limit_fails_beside_bracketed_text(nest):
    """The answer is one level; a stray value nested to the limit is dropped, one level more fails."""
    close = {"[": "]", '{"k": ': "}"}[nest]
    raw = json.dumps(answer(reasoning="MOCK " + "[" * 40 + "{" * 40))

    def stray(n: int) -> str:
        return raw[:-1] + ', "comment": ' + nest * n + "null" * (nest != "[") + close * n + "}"

    at_limit, past = stray(R.MAX_DEPTH - 1), stray(R.MAX_DEPTH)
    if nest == "[":
        assert [r["key"] for r in R.read_answer(at_limit, KEYS)[1]] == ["comment"]
    else:  # an object can hold a forecast, so the stray stays and fails as a stray
        with pytest.raises(R.ResponseError, match="template lacks"):
            R.read_answer(at_limit, KEYS)
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.read_answer(past, KEYS)


# ------------------------------------------------------------------------------- the unrepaired reading


def test_the_unrepaired_reading_refuses_a_repeated_key_and_deep_nesting():
    """`extract_json(repair=False)` checks repeated keys and nesting as the repaired reading does."""
    raw = json.dumps(answer(("dem_53.0",), cell=53.0))
    twice = raw.replace('"p": 0.4', '"p": 0.4, "p": 0.1', 1)
    assert json.loads(twice) != json.loads(raw)  # a plain parse keeps the second `p`
    for text in (twice, f"```json\n{twice}\n```"):
        with pytest.raises(R.ResponseError, match="names a key twice"):
            R.extract_json(text, repair=False)
    hidden = raw.replace('"forecasts": ', '"forecasts": {"dem_44.0": {"p": 0.1}}, "forecasts": ', 1)
    assert json.loads(hidden) == json.loads(raw)  # a plain parse hides the first `forecasts`
    with pytest.raises(R.ResponseError, match="names a key twice"):
        R.extract_json(hidden, repair=False)
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.extract_json(raw[:-1] + ', "comment": ' + "[" * 100_000 + "]" * 100_000 + "}", repair=False)
    assert R.extract_json(raw, repair=False) == json.loads(raw)

"""Reading a context's answer: the check against its template, which block counts, and the two
registered repairs. Every answer here is MOCK text."""

from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cutoff import response as R
from cutoff.jump import BINARY, CELLS, KEYS, QUANTITY, QUESTIONS


def answer(keys=KEYS, p=0.4, q=(44.0, 47.0, 49.0, 51.0, 54.0), cell=None, prior="none"):
    nodes = {}
    for question in QUESTIONS:
        if question in BINARY:
            fc = {k: {"p": p} for k in keys}
        else:
            fc = {k: dict(zip(R.QUANTILE_KEYS, q)) for k in keys}
        nodes[question] = {"forecasts": fc, "reasoning": "MOCK"}
    obj = {"forecaster": {"prior_context": prior}, "nodes": nodes}
    if cell is not None:
        obj["scenario"] = {"hinojosa_share": cell, "winner": R.expected_winner(cell).title()}
    return obj


def fenced(obj, tag="json") -> str:
    return f"```{tag}\n{json.dumps(obj, indent=1)}\n```"


# ----------------------------------------------------------------------------------------- the check


def test_a_filled_grid_template_passes():
    a = R.parse(answer(), KEYS)
    assert set(a.values) == set(QUESTIONS)
    for question in BINARY:
        assert a.values[question] == {k: 0.4 for k in KEYS}
    for question in QUANTITY:
        assert a.values[question][KEYS[0]] == [44.0, 47.0, 49.0, 51.0, 54.0]


@pytest.mark.parametrize("cell", CELLS)
def test_an_isolated_answer_must_restate_its_scenario(cell):
    key = (KEYS[CELLS.index(cell)],)
    assert R.parse(answer(key, cell=cell), key, cell).scenario["hinojosa_share"] == cell
    bad = answer(key, cell=cell)
    bad["scenario"]["winner"] = R.expected_winner(100 - cell).title()
    with pytest.raises(R.ResponseError):
        R.parse(bad, key, cell)
    missing = answer(key)
    with pytest.raises(R.ResponseError, match="scenario"):
        R.parse(missing, key, cell)
    fraction = answer(key, cell=cell)
    fraction["scenario"]["hinojosa_share"] = cell / 100
    assert R.parse(fraction, key, cell)
    off = answer(key, cell=cell)
    off["scenario"]["hinojosa_share"] = cell + 1
    with pytest.raises(R.ResponseError):
        R.parse(off, key, cell)


def test_both_names_in_the_winner_fail():
    cell = 53.0
    a = answer(("dem_53.0",), cell=cell)
    a["scenario"]["winner"] = "Hinojosa beats Abbott"
    with pytest.raises(R.ResponseError, match="winner"):
        R.parse(a, ("dem_53.0",), cell)


@pytest.mark.parametrize(
    "change, problem",
    [
        (lambda a: a["forecaster"].pop("prior_context"), "prior_context"),
        (lambda a: a["nodes"].pop("ercot_pause_lifted"), "ercot_pause_lifted"),
        (lambda a: a["nodes"]["ercot_pause_lifted"]["forecasts"].update({"dem_60.0": {"p": 0.1}}), "forecasts: 1 key"),
        (lambda a: a["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_44.0"].update({"p": 1.2}), "probability"),
        (lambda a: a["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_44.0"].update({"p": "40%"}), "probability"),
        (lambda a: a["nodes"]["senate_dem_share"]["forecasts"]["dem_44.0"].update({"p05": 60.0}), "decrease"),
        (lambda a: a["nodes"]["senate_dem_share"]["forecasts"]["dem_44.0"].update({"p95": 75.0}), "lie in"),
        (lambda a: a["nodes"].update({"extra_question": {"forecasts": {}}}), "nodes: 1 key"),
    ],
)
def test_each_defect_fails_with_its_problem_named(change, problem):
    a = answer()
    change(a)
    with pytest.raises(R.ResponseError, match=problem):
        R.parse(a, KEYS)


@settings(max_examples=300, deadline=None)
@given(st.floats(0.0, 1.0, allow_nan=False))
def test_a_number_or_a_plain_numeric_string_reads_as_itself(x):
    assert R._number(x) == x
    assert R._number(repr(x)) == x
    assert R._number(f"  {x!r} ") == x


@pytest.mark.parametrize("bad", ["1%", "0.5%", "0,1", "1,000", "", "abc", "nan", "inf", True, False, None, [0.1], {"p": 1}, 10**400, "1" * 400])
def test_anything_but_a_plain_number_reads_as_nothing(bad):
    assert R._number(bad) is None


# ------------------------------------------------------------------------------------- which block


@settings(max_examples=100, deadline=None)
@given(st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=1, max_size=4))
def test_the_last_block_that_names_nodes_counts(ps):
    text = "\n\nMOCK draft notes.\n\n".join(fenced(answer(p=p)) for p in ps)
    a, repairs = R.read_answer(text, KEYS)
    assert a.values["ercot_pause_lifted"]["dem_44.0"] == ps[-1]
    assert repairs == []


def test_a_passing_draft_does_not_stand_in_for_a_last_block_that_needs_a_repair():
    last = fenced(answer(p=0.99)).replace('"reasoning": "MOCK"\n  }', '"reasoning": "MOCK",\n  }', 1)
    assert last != fenced(answer(p=0.99))
    text = fenced(answer(p=0.11)) + "\nMOCK revision.\n" + last
    a, repairs = R.read_answer(text, KEYS)
    assert a.values["ercot_pause_lifted"]["dem_44.0"] == 0.99
    assert [r["repair"] for r in repairs] == ["trailing_comma"]


def test_a_last_block_that_does_not_parse_fails_the_answer():
    truncated = fenced(answer(p=0.99))[:-200] + "\n```"
    with pytest.raises(R.ResponseError, match="does not parse"):
        R.read_answer(fenced(answer(p=0.11)) + "\n" + truncated, KEYS)


@pytest.mark.parametrize("tag", ["", "json", "JSON", "text", "python"])
def test_a_fence_with_any_tag_pairs_with_its_own_closing_fence(tag):
    text = "```python\nweights = {1: 2}\n```\nMOCK.\n" + fenced(answer(p=0.3), tag)
    assert R.read_answer(text, KEYS)[0].values["ercot_pause_lifted"]["dem_44.0"] == 0.3


def test_an_unfenced_answer_reads_as_the_outermost_object():
    assert R.read_answer("MOCK preface " + json.dumps(answer(p=0.2)) + " MOCK end", KEYS)[0]


@pytest.mark.parametrize("text", ["no braces at all", "```json\n{\"nodes\": {\"a\": 1e999999}\n```"])
def test_no_object_or_an_unreadable_one_fails(text):
    with pytest.raises(R.ResponseError):
        R.read_answer(text, KEYS)


def test_an_integer_past_pythons_digit_limit_fails_as_a_response_error():
    text = '```json\n{"forecaster": {"prior_context": "none"}, "nodes": {"x": ' + "9" * 5000 + "}}\n```"
    with pytest.raises(R.ResponseError):
        R.read_answer(text, KEYS)


def test_a_huge_integer_probability_fails_as_a_response_error():
    a = json.dumps(answer()).replace('"p": 0.4', '"p": ' + "9" * 310, 1)
    with pytest.raises(R.ResponseError, match="probability"):
        R.read_answer(a, KEYS)


# ---------------------------------------------------------------------------------------- repairs

json_values = st.recursive(
    st.none() | st.booleans() | st.integers(-1000, 1000) | st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=8),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=6), inner, max_size=4),
    max_leaves=20,
)


def dumps_with_trailing_commas(v) -> str:
    if isinstance(v, dict):
        if not v:
            return "{}"
        return "{" + ", ".join(f"{json.dumps(k)}: {dumps_with_trailing_commas(x)}" for k, x in v.items()) + ", }"
    if isinstance(v, list):
        if not v:
            return "[]"
        return "[" + ", ".join(dumps_with_trailing_commas(x) for x in v) + ",\n ]"
    return json.dumps(v)


@settings(max_examples=300, deadline=None)
@given(json_values)
def test_the_comma_repair_leaves_valid_json_alone_and_mends_trailing_commas(v):
    text = json.dumps(v)
    fixed, removed = R._strip_trailing_commas(text)
    assert (fixed, removed) == (text, [])
    messy = dumps_with_trailing_commas(v)
    assert json.loads(R._strip_trailing_commas(messy)[0]) == v


@settings(max_examples=200, deadline=None)
@given(st.text(alphabet=',}]{["\\ a', max_size=12))
def test_the_comma_repair_never_touches_a_string(s):
    obj = {"k": s}
    text = json.dumps(obj)
    assert R._strip_trailing_commas(text)[0] == text


def test_an_answer_that_passes_as_written_gets_no_repair():
    assert R.read_answer(fenced(answer()), KEYS)[1] == []


def test_a_stray_key_without_an_object_goes_and_is_recorded():
    a = answer()
    a["nodes"]["ercot_pause_lifted"]["forecasts"]["note"] = "MOCK"
    a["nodes"]["comment"] = None
    out, repairs = R.read_answer(fenced(a), KEYS)
    assert sorted((r["repair"], r["key"]) for r in repairs) == [("dropped_key", "comment"), ("dropped_key", "note")]
    assert set(out.values["ercot_pause_lifted"]) == set(KEYS)


def test_a_stray_key_that_holds_an_object_is_not_repaired():
    a = answer()
    a["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_60.0"] = {"p": 0.5}
    with pytest.raises(R.ResponseError, match="forecasts: 1 key"):
        R.read_answer(fenced(a), KEYS)


def _twice(text: str, member: str, first: str) -> str:
    """`text` with a member `first` written just before the first `member` of the same name."""
    return text.replace(member, first + ", " + member, 1)


ISOLATED = json.dumps(answer(("dem_53.0",), cell=53.0))
DUPLICATES = {
    # The reviewer's case: forecasts at the other five shares (and 0.1 at the assigned one), then a
    # second `forecasts` with the assigned share alone.
    "forecasts": _twice(ISOLATED, '"forecasts": ', '"forecasts": ' + json.dumps({k: {"p": 0.1} for k in KEYS})),
    "p": _twice(ISOLATED, '"p": 0.4', '"p": 0.1'),
    "nodes": _twice(ISOLATED, '"nodes": ', '"nodes": {}'),
    "a stray key": _twice(ISOLATED, '"forecaster": ', '"MOCK-SENTINEL": 1, "MOCK-SENTINEL": 2'),
    "winner": _twice(ISOLATED, '"winner": ', '"winner": "Abbott"'),
}


@pytest.mark.parametrize("comma", [False, True], ids=["as written", "after the comma repair"])
@pytest.mark.parametrize("where", DUPLICATES)
def test_a_key_named_twice_in_one_object_fails_at_any_depth(where, comma):
    """json.loads keeps the last of two members with one name, so a second `forecasts` could hide the
    first: an object that names a key twice fails the answer, read as written or after the comma repair."""
    text = DUPLICATES[where]
    assert json.loads(text) == json.loads(ISOLATED) or where == "a stray key"  # a plain parse hides it
    if comma:  # a trailing comma sends the answer through the repaired reading
        text = text[:-1] + ",}"
        assert R.read_answer(ISOLATED[:-1] + ",}", ("dem_53.0",), 53.0)[1][0]["repair"] == "trailing_comma"
    with pytest.raises(R.ResponseError, match="names a key twice") as exc:
        R.read_answer(text, ("dem_53.0",), 53.0)
    assert all("MOCK-SENTINEL" not in p for p in exc.value.problems)


def _nested(depth: int, comma: bool = False) -> str:
    """A MOCK grid answer with a stray `comment` that holds lists nested `depth` deep."""
    return json.dumps(answer())[:-1] + ', "comment": ' + "[" * depth + "]" * depth + ("," if comma else "") + "}"


@pytest.mark.parametrize("comma", [False, True])
@pytest.mark.parametrize("depth", [600, 5000, 100_000])
def test_a_stray_value_nested_too_deep_fails_as_an_answer_error(depth, comma):
    """A deep value raised RecursionError past the answer check and left the attempt submitted."""
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.read_answer(_nested(depth, comma), KEYS)


def test_the_nesting_limit_sits_well_above_the_template():
    """The template nests five deep (the answer, nodes, a question, forecasts, a share)."""
    assert R.MAX_DEPTH >= 20
    out, repairs = R.read_answer(_nested(R.MAX_DEPTH - 1), KEYS)  # the answer itself is one level
    assert [r["key"] for r in repairs] == ["comment"]
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.read_answer(_nested(R.MAX_DEPTH), KEYS)
    with pytest.raises(R.ResponseError, match="nests deeper than"):
        R.read_answer(_nested(R.MAX_DEPTH, comma=True), KEYS)


def test_keys_for_each_arm():
    assert R.keys_for("grid", "all") == (KEYS, None)
    for c, k in zip(CELLS, KEYS):
        assert R.keys_for("alone", k) == ((k,), c)
        assert R.keys_for("told", k) == ((k,), c)


@pytest.mark.parametrize("share, ok", [(49.5, True), (49.54, True), (49.46, True), (49.56, False), (49.44, False), (0.495, True), (0.4956, False)])
def test_the_restated_share_must_sit_within_a_twentieth_of_a_point(share, ok):
    key = ("dem_49.5",)
    a = answer(key, cell=49.5)
    a["scenario"]["hinojosa_share"] = share
    if ok:
        assert R.parse(a, key, 49.5)
    else:
        with pytest.raises(R.ResponseError, match="is not the assigned 49.5"):
            R.parse(a, key, 49.5)


def test_no_problem_echoes_what_the_model_wrote():
    """Problems go to a public table, and a model's text can quote its evidence file."""
    news = "MOCK news sentence that an evidence file could hold, quoted in place of a number. " * 3
    key = ("dem_53.0",)
    a = answer(key, cell=53.0)
    a["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_53.0"]["p"] = news
    a["nodes"]["senate_dem_share"]["forecasts"]["dem_53.0"]["p50"] = news
    a["nodes"]["ercot_pause_lifted"]["forecasts"][news] = {"p": 0.5}
    a["nodes"][news] = {"forecasts": {}}
    a["scenario"]["hinojosa_share"] = news
    a["scenario"]["winner"] = news
    with pytest.raises(R.ResponseError) as exc:
        R.parse(a, key, 53.0)
    problems = exc.value.problems
    assert len(problems) >= 6 and all("MOCK news" not in p for p in problems), problems
    assert any("a string of" in p for p in problems)


# MOCK sentinels as the answer's JSON writes them: an account number unquoted, negative, with a fraction
# and in exponent form, a lane path as text, and a list that holds both.
SENTINELS = (
    "4111111111111111", "-4111111111111111", "4111111111111111.5", "4.111111111111111e15",
    '"MOCK-SENTINEL /Users/MOCK-lane/x"', '["MOCK-SENTINEL", 4111111111111111]',
)  # fmt: skip
# Each field the check reports on: where it sits, and how its problem starts. Text in a text field passes.
SENTINEL_FIELDS = {
    "forecaster.model": ("forecaster", "model"),
    "forecaster.notes": ("forecaster", "notes"),
    "forecaster.prior_context": ("forecaster", "prior_context"),
    "ercot_pause_lifted[dem_53.0] p": ("nodes", "ercot_pause_lifted", "forecasts", "dem_53.0", "p"),
    "senate_dem_share[dem_53.0] p05": ("nodes", "senate_dem_share", "forecasts", "dem_53.0", "p05"),
    "senate_dem_share[dem_53.0] p50": ("nodes", "senate_dem_share", "forecasts", "dem_53.0", "p50"),
    "senate_dem_share[dem_53.0] p95": ("nodes", "senate_dem_share", "forecasts", "dem_53.0", "p95"),
    "ercot_pause_lifted.reasoning": ("nodes", "ercot_pause_lifted", "reasoning"),
    "ercot_pause_lifted.sources": ("nodes", "ercot_pause_lifted", "sources"),
    "scenario.hinojosa_share": ("scenario", "hinojosa_share"),
    "scenario.winner": ("scenario", "winner"),
}
TEXT_FIELDS = ("forecaster.model", "forecaster.notes", "forecaster.prior_context", "ercot_pause_lifted.reasoning")


@pytest.mark.parametrize(
    "field, value",
    [(f, v) for f in SENTINEL_FIELDS for v in SENTINELS if not (f in TEXT_FIELDS and v.startswith('"'))],
)
def test_no_public_problem_copies_a_value_from_any_field(field, value):
    """Problems go to the public tables: they carry fixed wording and counts, never a number or text the
    model wrote, even a number written unquoted."""
    key = ("dem_53.0",)
    a = answer(key, cell=53.0)
    *parents, leaf = SENTINEL_FIELDS[field]
    place = a
    for k in parents:
        place = place[k]
    place[leaf] = "MOCK_VALUE_MARKER"
    text = fenced(a).replace('"MOCK_VALUE_MARKER"', value, 1)
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer(text, key, 53.0)
    problems = exc.value.problems
    assert any(p.startswith(field.split(" ")[0]) for p in problems), problems
    for p in problems:
        for sentinel in ("4111111111111111", "4.111111111111111e15", "MOCK-SENTINEL", "MOCK-lane", "Users"):
            assert sentinel not in p, problems


def test_a_json_error_names_no_text_from_the_answer():
    with pytest.raises(R.ResponseError) as exc:
        R.read_answer('```json\n{"nodes": 4111111111111111 MOCK-SENTINEL}\n```', KEYS)
    assert all("4111111111111111" not in p and "MOCK-SENTINEL" not in p for p in exc.value.problems)
    assert "does not parse" in exc.value.problems[0]


# ------------------------------------------------------------------------------ the template's keys


def _keys_of(obj):
    return {k: _keys_of(v) for k, v in obj.items()} if isinstance(obj, dict) else None


@pytest.mark.parametrize("arm", ["grid", "alone", "told"])
def test_the_parser_checks_the_template_each_brief_gives(arm):
    """The keys `parse` allows are the keys of the template in the committed brief."""
    from pathlib import Path

    text = (Path(__file__).parent.parent / "briefs" / f"{arm}.md").read_text()
    block = text.split("## Response template", 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0]
    if arm == "grid":
        assert _keys_of(json.loads(block)) == _keys_of(R.template(KEYS))
    else:
        assert _keys_of(json.loads(block.replace("<<KEY>>", "dem_53.0"))) == _keys_of(R.template(("dem_53.0",), 53.0))


def test_forecasts_for_other_scenarios_fail_wherever_they_sit():
    """An isolated answer may not carry forecasts at other shares, inside a forecast or beside it."""
    key = ("dem_53.0",)
    others = {k: {"p": 0.3} for k in KEYS if k != "dem_53.0"}
    inside = answer(key, cell=53.0)
    inside["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_53.0"]["other_scenarios"] = others
    top = answer(key, cell=53.0)
    top["other_scenarios"] = others
    in_scenario = answer(key, cell=53.0)
    in_scenario["scenario"]["also"] = {"hinojosa_share": 47.0}
    for a in (inside, top, in_scenario):
        with pytest.raises(R.ResponseError, match="the template lacks"):
            R.read_answer(fenced(a), key, 53.0)


def test_a_grid_answer_with_a_scenario_object_fails():
    a = answer()
    a["scenario"] = {"hinojosa_share": 53.0, "winner": "Hinojosa"}
    with pytest.raises(R.ResponseError, match="the answer: 1 key"):
        R.read_answer(fenced(a), KEYS)


def test_a_stray_scalar_at_any_level_goes_and_is_recorded():
    key = ("dem_53.0",)
    a = answer(key, cell=53.0)
    a["nodes"]["ercot_pause_lifted"]["forecasts"]["dem_53.0"]["confidence"] = "MOCK"
    a["scenario"]["party"] = "MOCK"
    a["forecaster"]["version"] = 2
    a["comment"] = None
    out, repairs = R.read_answer(fenced(a), key, 53.0)
    assert sorted((r["where"], r["key"]) for r in repairs) == [
        ("forecaster", "version"), ("nodes.ercot_pause_lifted.forecasts.dem_53.0", "confidence"),
        ("scenario", "party"), ("the answer", "comment"),
    ]  # fmt: skip
    assert out.values["ercot_pause_lifted"] == {"dem_53.0": 0.4}


@pytest.mark.parametrize(
    "change",
    [
        lambda a: a["forecaster"].update({"notes": {"dem_47.0": 0.3}}),
        lambda a: a["forecaster"].update({"model": ["MOCK"]}),
        lambda a: a["nodes"]["ercot_pause_lifted"].update({"reasoning": {"dem_47.0": 0.3}}),
        lambda a: a["nodes"]["ercot_pause_lifted"].update({"sources": [{"dem_47.0": 0.3}]}),
        lambda a: a["nodes"]["ercot_pause_lifted"].update({"sources": "MOCK"}),
    ],
)
def test_a_text_field_that_holds_anything_but_text_fails(change):
    a = answer()
    change(a)
    with pytest.raises(R.ResponseError, match="must be"):
        R.read_answer(fenced(a), KEYS)


def test_the_text_fields_may_stay_empty_or_be_left_out():
    a = answer()
    a["forecaster"].update({"model": None, "notes": "MOCK"})
    a["nodes"]["ercot_pause_lifted"]["sources"] = ["https://example.org/MOCK"]
    a["nodes"]["senate_dem_share"].pop("reasoning")
    assert R.read_answer(fenced(a), KEYS)[1] == []


@pytest.mark.parametrize(
    "winner, ok",
    [
        ("Hinojosa", True), ("hinojosa", True), (" HINOJOSA. ", True), ("Gina Hinojosa", True),
        ("Hinojosa did not win", False), ("Not Hinojosa", False), ("Hinojosa's opponent", False),
        ("Gina Hinojosa (D)", True), ("Hinojosa, Democrat", True), ("Governor Hinojosa", True),
        ("Hinojosa (R)", False), ("Hinojosa wins", False), ("Hinojosa (D) did not win", False),
        ("Abbott", False), ("Greg Abbott", False), ("Hinojosa, Abbott", False), ("Hinojosa (D), Abbott (R)", False),
        ("", False), (None, False), (53, False),
        ("State Rep. Gina Hinojosa (D)", True), ("Gov.-elect Gina Hinojosa", True), ("Gina Hinojosa (D-TX)", True),
        ("Democrat Gina Hinojosa", True), ("Hinojosa (Rep.)", False), ("Republican Gina Hinojosa", False),
        ("Hinojosa?", False), ("Hinojosa (50%)", False), ("Hinojosa \u2713", False), ("Hinojosa/Abbott", False),
    ],
)  # fmt: skip
def test_the_winner_must_be_the_surname_or_full_name_and_nothing_else(winner, ok):
    key = ("dem_53.0",)
    a = answer(key, cell=53.0)
    a["scenario"]["winner"] = winner
    if ok:
        assert R.parse(a, key, 53.0)
    else:
        with pytest.raises(R.ResponseError, match="winner"):
            R.parse(a, key, 53.0)
    assert R.names_winner("Greg Abbott", "abbott") and R.names_winner("abbott", "abbott")
    assert R.names_winner("Gov. Greg Abbott (R)", "abbott") and not R.names_winner("Abbott (D)", "abbott")


@pytest.mark.parametrize(
    "winner, surname, ok",
    [
        ("(Rep.) Gina Hinojosa", "hinojosa", False), ("(Dem.) Greg Abbott", "abbott", False),
        ("(Rep.) Democrat Gina Hinojosa", "hinojosa", False), ("(Dem.) Republican Greg Abbott", "abbott", False),
        ("(D-TX) Gina Hinojosa", "hinojosa", True), ("(R-TX) Greg Abbott", "abbott", True),
        ("Democratic State Rep. Gina Hinojosa", "hinojosa", True), ("Republican Gov. Greg Abbott", "abbott", True),
        ("(Dem.) Gina Hinojosa", "hinojosa", True), ("(Rep.) Greg Abbott", "abbott", True),
        ("Rep. Gina Hinojosa", "hinojosa", True), ("Rep. Greg Abbott", "abbott", True),
        ("Dem. Gina Hinojosa", "hinojosa", True), ("Dem. Greg Abbott", "abbott", False),
        ("GOP Gov. Greg Abbott", "abbott", True), ("GOP Gina Hinojosa", "hinojosa", False),
        ("Gina Hinojosa, Rep.", "hinojosa", False), ("Greg Abbott, Rep.", "abbott", True),
        ("Texas Gov. Greg Abbott", "abbott", True), ("Texas Gov.-elect Gina Hinojosa", "hinojosa", True),
        ("Gina Hinojosa (D) (R)", "hinojosa", False), ("Gina Hinojosa (Governor)", "hinojosa", False),
        ("Gina Hinojosa ((D))", "hinojosa", False), ("Gina Hinojosa (D", "hinojosa", False),
    ],
)  # fmt: skip
def test_a_party_label_in_parentheses_differs_from_the_title_rep(winner, surname, ok):
    """Inside parentheses "Rep." marks Abbott's party. Outside them it is Hinojosa's seat, a title before
    her name only, and Abbott's own label anywhere. A party word may stand before the titles."""
    assert R.names_winner(winner, surname) is ok


# Party labels in pairs, (Hinojosa's, Abbott's). {p} takes one inside parentheses and {w} one outside them,
# leaving out "Rep.", Hinojosa's seat and Abbott's label there (tests/test_r3_response.py checks every party
# word); {P} and {W} take the rival's label of the same pair.
LABELS_IN_PARENS = (("D", "R"), ("Dem.", "Rep."), ("Dem", "Rep"), ("Democrat", "Republican"), ("Democratic", "GOP"))
LABELS_OUTSIDE = (("D", "R"), ("Dem", "GOP"), ("Democrat", "Republican"), ("Democratic", "Republican"))
FIRST = {"hinojosa": ("Gina",), "abbott": ("Greg", "Gregory")}
# (form, verdict with the candidate's own party, verdict with the rival's party)
WINNER_FORMS = (
    ("{name}", True, True), ("{first} {name}", True, True), ("Governor {name}", True, True),
    ("Gov.-elect {first} {name}", True, True), ("Governor-elect {first} {name}", True, True),
    ("State Rep. {first} {name}", True, True), ("Rep. {name}", True, True), ("Texas Gov. {first} {name}", True, True),
    ("Mr. {name}", True, True), ("Ms. {name}", True, True), ("Dr. {name}", True, True),
    ("{name} ({p})", True, False), ("{first} {name} ({p}-TX)", True, False), ("({p}) {first} {name}", True, False),
    ("({p}-TX) {first} {name}", True, False), ("{first} {name}, {w}", True, False),
    ("{first} {name}, {w}-TX", True, False), ("{w} {first} {name}", True, False),
    ("{w} State Representative {first} {name}", True, False), ("State Representative {w} {first} {name}", True, False),
    ("{w} Gov.-elect {first} {name} ({p})", True, False), ("Gov. {first} {name} ({p})", True, False),
    ("Rep. {first} {name} ({p})", True, False), ("({p}) Representative {first} {name}", True, False),
    ("({P}) {w} {first} {name}", False, False), ("{w} {first} {name} ({P})", False, False),
    ("{first} {name}, Representative", False, False), ("{first} {name} Representative", False, False),
    ("not {name}", False, False), ("{name} did not win", False, False), ("{name} ({p}) did not win", False, False),
    ("{name} wins", False, False), ("{name}?", False, False), ("{name}'s opponent", False, False),
    ("{name} (1)", False, False), ("{first}", False, False), ("{name} {name}", False, False),
    ("{name}, {rival}", False, False), ("{name} ({p}), {rival} ({P})", False, False),
)  # fmt: skip


@pytest.mark.parametrize("form, own, other", WINNER_FORMS)
def test_the_winner_rule_treats_both_candidates_alike(form, own, other):
    """Each wording, written for either candidate with that candidate's party label or the rival's, gets
    the same verdict for both, so the rule cannot fail the cells one candidate wins more often. Every
    first name and every pair of labels above counts."""
    wrong = []
    for cand, rival in (("hinojosa", "abbott"), ("abbott", "hinojosa")):
        side = 0 if cand == "hinojosa" else 1
        for first in FIRST[cand]:
            for in_parens in LABELS_IN_PARENS:
                for outside in LABELS_OUTSIDE:
                    for mine, expected in ((side, own), (1 - side, other)):
                        text = form.format(
                            name=cand.title(), first=first, rival=rival.title(), p=in_parens[mine],
                            w=outside[mine], P=in_parens[1 - mine], W=outside[1 - mine],
                        )  # fmt: skip
                        if R.names_winner(text, cand) is not expected:
                            wrong.append((cand, text, expected))
    assert not wrong, wrong

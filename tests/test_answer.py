from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from mock import answer, fenced

from cutoff.answer import AnswerError, extract, forecasts
from cutoff.jump import BINARY, KEYS, QUESTIONS

SENATE = "senate_dem_share"


def fails(text, keys=KEYS, match=None):
    with pytest.raises(AnswerError, match=match):
        forecasts(text, keys)


def test_a_complete_answer_gives_a_number_for_every_question_and_share():
    got = forecasts(fenced(answer(p=lambda q, k: 0.1 + KEYS.index(k) / 10)), KEYS)
    assert set(got) == {(q, k) for q in QUESTIONS for k in KEYS}
    assert got["ercot_pause_lifted", "dem_53.0"] == pytest.approx(0.5)
    assert got[SENATE, "dem_44.0"] == [46, 49, 50, 51, 54]


def test_the_last_block_that_holds_nodes_counts():
    early, late = fenced(answer(p=0.2)), fenced(answer(p=0.7))
    got = forecasts(early + "\n" + late + "\n```text\nMOCK\n```", KEYS)
    assert got["ercot_pause_lifted", "dem_44.0"] == 0.7


@pytest.mark.parametrize("ends", [("\n", "\n"), ("\n", "\r\n"), ("\r\n", "\n"), ("\r\n", "\r\n"), ("\r", "\r")])
def test_line_endings_do_not_change_which_block_counts(ends):
    early, late = (fenced(answer(p=p)).replace("\n", end) for p, end in zip((0.1, 0.9), ends))
    assert forecasts(early + ends[0] + late, KEYS)["ercot_pause_lifted", "dem_44.0"] == 0.9


def test_an_answer_without_a_fence_is_read_from_its_braces():
    assert forecasts("MOCK " + json.dumps(answer()) + " MOCK", KEYS)


def test_trailing_commas_and_extra_keys_pass():
    text = fenced(answer(extra_key={"p": 2})).replace('"sources": []\n', '"sources": [],\n')
    assert ",\n  }" in text
    assert forecasts(text, KEYS)


def test_only_a_comma_after_a_value_is_dropped_and_strings_stay_as_written():
    text = fenced(answer())
    broken = text.replace('"sources": []', '"sources": ["MOCK, ]",\n ]')
    assert extract(broken)["nodes"][SENATE]["sources"] == ["MOCK, ]"]
    for end in ('"a",', "1 ,", "true,", "[],", "{},", "null,\n"):
        assert forecasts(text.replace('"sources": []', f'"sources": [{end}]'), KEYS)
    for bad in ("[,]", "[1,,]", "[,1]"):
        fails(text.replace('"sources": []', f'"sources": {bad}'), match="does not parse")


def test_a_one_share_answer_needs_only_its_own_share():
    key = ("dem_49.5",)
    got = forecasts(fenced(answer(keys=key)), key)
    assert set(got) == {(q, key[0]) for q in QUESTIONS}
    fails(fenced(answer(keys=key)), ("dem_50.5",), "missing")
    fails(fenced(answer(keys=key)), KEYS, "missing")


@pytest.mark.parametrize("bad", [None, "0.4", True, [0.4], {}])
def test_a_probability_must_be_a_number(bad):
    fails(fenced(answer(p=bad)), match="no number")


@pytest.mark.parametrize("bad", [-0.01, 1.01, 40])
def test_a_probability_must_lie_from_0_to_1(bad):
    fails(fenced(answer(p=bad)), match="out of range")


def test_nan_and_infinity_fail():
    for name in ("NaN", "Infinity", "-Infinity"):  # anywhere, since none of them is JSON
        fails(fenced(answer(p=0.4)).replace("0.4", name), match="does not parse")
        fails(fenced(answer(extra=0.25)).replace("0.25", name), match="does not parse")
    for big in ("1e999", "9" * 501):
        fails(fenced(answer(p=0.4)).replace("0.4", big), match="out of range")


def test_a_reply_too_long_or_deep_to_read_fails_cleanly():
    fails(fenced(answer(p=0.4)).replace("0.4", "9" * 5000), match="does not parse")
    fails('{"nodes": ' + "[" * 200_000 + "]" * 200_000 + "}", match="does not parse")


def test_a_key_named_twice_fails_wherever_it_stands():
    text = fenced(answer(p=0.4))
    fails(text.replace('"p": 0.4', '"p": 0.9, "p": 0.4', 1), match="twice")
    fails(text.replace('"notes": "none"', '"notes": "none", "notes": "none"'), match="twice")


def test_quantiles_must_not_decrease_and_must_stay_in_bounds():
    a = answer()
    a["nodes"][SENATE]["forecasts"]["dem_47.0"]["p25"] = 53
    fails(fenced(a), match="quantiles decrease")
    fails(fenced(answer(mid=67)), match="out of range")
    del a["nodes"][SENATE]["forecasts"]["dem_47.0"]["p25"]
    fails(fenced(a), match="missing")


@pytest.mark.parametrize("text", ["", "MOCK", "{", "}{", "```json\n{\"nodes\": \n```", '{"nodes": 1, "nodes": 2}', "[1]", '{"nodes": []}', '{"nodes": null}', "{}"])
def test_text_that_holds_no_answer_fails_and_raises_nothing_else(text):
    fails(text)


@given(st.text(max_size=200))
@settings(deadline=None)
def test_any_text_passes_or_fails_cleanly(text):
    try:
        forecasts(text, KEYS)
    except AnswerError as e:
        assert text not in str(e) or len(text) < 30


@given(st.sampled_from(BINARY), st.sampled_from(KEYS), st.floats(0, 1))
@settings(deadline=None)
def test_each_number_lands_on_its_own_question_and_share(q, k, p):
    got = forecasts(fenced(answer(p=lambda a, b: p if (a, b) == (q, k) else 0.5)), KEYS)
    assert got.pop((q, k)) == p
    assert all(v == 0.5 for (a, _), v in got.items() if a in BINARY)

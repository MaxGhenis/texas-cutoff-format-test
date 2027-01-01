from __future__ import annotations

import csv
import importlib.util
import json
import re
from collections import Counter

import pytest

from cutoff import build, design, evidence, paths, prompts, sources
from cutoff.jump import CELLS, KEYS, QUESTIONS

MOCK_EVIDENCE = "MOCK evidence line one.\nMOCK evidence line two."


def table(name):
    with (paths.DESIGN / name).open() as f:
        return list(csv.DictReader(f))


def test_896_contexts_two_in_each_cell_of_the_design():
    rows = design.context_rows()
    assert len(rows) == 896 == len({r["context"] for r in rows})
    per = Counter((r["file"], r["model"], r["arm"], r["cell"]) for r in rows)
    assert len(per) == 16 * 4 * 7 and set(per.values()) == {2}
    assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", r["context"]) for r in rows)


def test_the_first_batch_is_one_whole_file_on_every_model():
    first = [r for r in design.context_rows() if r["batch"] == "first"]
    assert {r["file"] for r in first} == {design.first_file()}
    assert Counter(r["model"] for r in first) == {m: 14 for m in design.MODELS}


def test_each_pair_holds_one_model_of_each_family_at_the_research_runs_effort():
    for pair in design.PAIRS.values():
        assert [(design.MODELS[m]["family"], design.MODELS[m]["effort"]) for m in pair] == [("opus", "medium"), ("sol", "max")]
    assert sorted(m for pair in design.PAIRS.values() for m in pair) == sorted(design.MODELS)


def test_the_committed_tables_are_the_designs():
    assert table("contexts.csv") == [{k: str(v) for k, v in r.items()} for r in design.context_rows()]
    rows = table("prompts.csv")
    assert len(rows) == 112 == len({r["prompt"] for r in rows}) == len({r["sha256"] for r in rows})
    assert {r["prompt"] for r in rows} == {r["prompt"] for r in design.context_rows()}


def test_planned_error_matches_a_simulation():
    import numpy as np

    from cutoff.jump import WEIGHTS

    rng = np.random.default_rng(1)
    y = rng.normal(0, 5, (4000, 2, 16, 2, 2, 6)) @ WEIGHTS  # arm, file, model, replicate
    gaps = (y[:, 0] - y[:, 1]).mean(axis=(1, 2, 3))
    assert gaps.std() == pytest.approx(design.planned_se(5), rel=0.05)
    gaps += rng.normal(0, 4, (4000, 16)).mean(axis=1)  # a true gap that varies by 4 points between files
    assert gaps.std() == pytest.approx(design.planned_se(5, 4), rel=0.05)


@pytest.mark.parametrize("arm, cell", prompts.variants())
def test_each_prompt_holds_its_scenario_and_the_evidence_once(arm, cell):
    text = prompts.render(arm, cell, MOCK_EVIDENCE)
    assert not any(p in text for p in prompts.PLACEHOLDERS)
    assert text.count(MOCK_EVIDENCE) == text.count(prompts.EVIDENCE_OPEN) == text.count(prompts.EVIDENCE_CLOSE) == 1
    if cell is None:
        assert all(k in text for k in KEYS)
    else:
        key = prompts.cell_key(cell)
        assert f"{cell:g}% of the two-party vote" in text and f"so {prompts.winner(cell)} wins" in text
        assert key in text and not any(k in text for k in KEYS if k != key)


def test_the_arms_ask_the_same_questions_from_the_same_facts():
    grid, alone = prompts.brief("grid"), prompts.brief("alone")
    section = lambda t, a, b: t[t.index(a) : t.index(b)]  # noqa: E731
    assert section(grid, "## Context", "## Evidence file") == section(alone, "## Context", "## Evidence file")
    for q in QUESTIONS:
        drop = lambda t: re.sub(r"- Forecasts: .*\n", "", section(t, f"### `{q}`", "- Resolution"))  # noqa: E731
        assert drop(grid) == drop(alone)
    reading = section(grid, "Where a question's heading", "## The vote")
    assert reading in alone and "whether that is Abbott or Hinojosa" in reading


def test_render_refuses_a_bad_scenario_or_evidence():
    for args in (("alone", 50.0, "MOCK"), ("grid", 44.0, "MOCK"), ("grid", None, prompts.EVIDENCE_CLOSE), ("told", 44.0, "MOCK")):
        with pytest.raises(ValueError):
            prompts.render(*args)
    assert [prompts.winner(c) for c in CELLS] == ["Abbott"] * 3 + ["Hinojosa"] * 3


def test_the_committed_briefs_are_what_the_script_writes(capsys):
    if not (paths.PUBLIC_TEXAS / "prompts" / "forecaster.md").exists():
        pytest.skip("the public Texas repository is not on this machine")
    spec = importlib.util.spec_from_file_location("make_briefs", paths.ROOT / "scripts" / "make_briefs.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--check"]) == 0, capsys.readouterr().out


def test_files_table_records_every_file_and_its_sources():
    data = json.loads((paths.DESIGN / "files.json").read_text())
    assert data["header"] == evidence.HEADER
    assert [r["label"] for r in data["files"]] == list(sources.LABELS)
    assert all(r["sources"] and len(r["sha256"]) == 64 for r in data["files"])


def test_reference_means_match_the_paper():
    means = json.loads((paths.DESIGN / "reference.json").read_text())["family_mean_jump"]
    want = {"opus": (-21.93, 14.12), "sol": (-8.29, 18.24)}
    for m, pair in want.items():
        assert [means[m][q] for q in design.PRIMARY] == pytest.approx(pair, abs=0.006)


def test_reader_lists_hold_keys_and_no_text():
    for name in ("reader_removals.csv", "reader_keeps.csv"):
        assert all(re.fullmatch(r"[0-9a-f]{64}", r["key"]) for r in table(name))


def test_reference_check_allows_last_bit_rounding_and_nothing_more():
    ref = {"a": [1.0, {"b": 2.0}]}
    assert build.first_difference(ref, {"a": [1.0 + 2e-16, {"b": 2.0}]}) is None
    assert build.first_difference(ref, {"a": [1.0, {"b": 2.001}]}).startswith("$.a[1].b")

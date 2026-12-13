"""Fix run 8, wave 3: the third place Hinojosa's seat does not read as a title, which the wave 2 response verifier
found and `response.names_winner`'s docstring now names. Verdicts follow the wave 2 ruling; only the wording moved."""

import pytest

from cutoff import response as R


@pytest.mark.parametrize("winner, ok", [
    ("TX Rep-Rep Gina Hinojosa", True), ("TX -Rep Gina Hinojosa", False),
    ("Rep- Rep TX Gina Hinojosa", True), ("Rep-  TX Gina Hinojosa", False),
    ("Rep,-TX Gina Hinojosa", False), ("TX-Rep Gina Hinojosa", False),
    ("Gov. Rep. Elect Gina Hinojosa", False), ("Rep TX Gina Hinojosa", True),
])  # fmt: skip
def test_the_three_places_the_seat_is_no_title(winner, ok):
    assert R.names_winner(winner, "hinojosa") is ok


def test_the_docstring_counts_three_places():
    assert "In three places the seat does not read that way" in R.names_winner.__doc__
    assert "In two places" not in R.names_winner.__doc__


README = (__import__("pathlib").Path(__file__).resolve().parents[1] / "README.md").read_text()


@pytest.mark.parametrize("winner, surname, ok", [
    ("Gina Hinojosa, TX-D", "hinojosa", True), ("Gina Hinojosa, Dem.", "hinojosa", True),
    ("Rep. Gina Hinojosa", "hinojosa", True), ("Rep TX Gina Hinojosa", "hinojosa", True),
    ("R-TX Greg Abbott", "abbott", True), ("Greg Abbott, R TX", "abbott", True), ("Greg Abbott, Rep.", "abbott", True),
    ("Gina Hinojosa (D) TX", "hinojosa", False), ("Gina Rep. Hinojosa", "hinojosa", False),
    ("Gina Hinojosa, Rep.", "hinojosa", False), ("(Rep.) Gina Hinojosa", "hinojosa", False),
    ("TX-Rep Gina Hinojosa", "hinojosa", False), ("Dem-TX Greg Abbott", "abbott", False),
    ("Dem. Greg Abbott", "abbott", False),
])  # fmt: skip
def test_every_full_winner_example_in_the_readme_gets_the_verdict_it_states(winner, surname, ok):
    """README.md quotes these wordings with their verdicts; each must stay in the README and in the code."""
    assert f'"{winner}"' in README
    assert R.names_winner(winner, surname) is ok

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

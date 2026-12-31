"""Pending experiments from PRs with missing fields, at their edges (#6491)."""

from openinterpretability.builder.registry import pending

BRANCH = "experiment/m--x-L1-N2-positive"


def _pr(**fields):
    return {"number": 3, "url": "u", "headRefName": BRANCH, "isCrossRepository": False} | fields


def test_a_pr_with_no_branch_is_not_listed():
    pr = _pr()
    del pr["headRefName"]
    assert pending.parse(pr) is None


def test_a_pr_that_does_not_say_where_it_comes_from_is_not_listed():
    pr = _pr()
    del pr["isCrossRepository"]
    assert pending.parse(pr) is None


def test_a_pr_with_no_date_has_an_empty_opened_date():
    assert pending.parse(_pr()) == pending.Pending(
        number=3, url="u", model_slug="m--x", layer=1, unit="N2", pole="positive",
        kind="explore", draft=False, opened="",
    )  # fmt: skip

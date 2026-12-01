"""Which started issues an open issue blocks, for ``scripts/next_issue.py`` (#8222).

``next_issue.pick`` skips a blocked candidate. A started issue of this agent's goes the same
way through :func:`unblocked`, so a paused issue can't hide every other pick.
"""

from __future__ import annotations

from collections.abc import Callable


def unblocked(issues: list[dict], blocked: dict, open_blockers: Callable) -> list[dict]:
    """The issues in ``issues`` that no open issue blocks, as ``next_issue.pick`` keeps (#8222).

    A started issue can wait on another one, for example by the maintainer's reply.
    Without this check, it would come first on every run and hide every other pick.

    Args:
        issues: The issues, in order.
        blocked: Gets each blocked issue's number and its open blockers.
        open_blockers: Gives an issue's open blockers, as ``next_issue.open_blockers``.

    Returns:
        The issues that are not blocked, in their order.
    """
    out = []
    for issue in issues:
        number = str(issue["number"])
        if by := open_blockers(number):
            blocked[number] = by
            continue
        out.append(issue)
    return out

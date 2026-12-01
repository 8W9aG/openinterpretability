"""What open pull requests and claim branches claim: the units they work on.

The planner gives a claimed unit less weight, so that two PRs rarely study one unit.
:func:`open_pr_claims` reads the PRs, and :func:`branch_claims` the branches by which a
batching loop claims a unit without a PR (#8213). :func:`unit_claims` gives both.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence

FORK_CLAIM = re.compile(r"^experiment/[A-Za-z0-9._-]+$")
"""The branch name by which a PR from a fork claims one unit."""

CLAIM_PREFIX = "claim/experiment/"
"""The branches by which a batching loop claims a unit without a PR (``loop_batch``, #8213)."""

BATCH_PREFIX = "batch/"
"""The branches of batch PRs, whose body names the units they claim (``loop_batch``)."""


class ForkClaim(str):
    """The one unit key that a PR from a fork claims. It matches only an equal key."""

    __slots__ = ()


def claimed(key: str, claims: Sequence[str]) -> bool:
    """Return whether an open PR in ``claims`` claims the unit key or slug ``key``.

    A PR from this repository claims each key that its text contains. A
    :class:`ForkClaim` claims only the key that is equal to it.
    """
    return any(key == c if isinstance(c, ForkClaim) else key in c for c in claims)


def _fork_claim(branch: str) -> ForkClaim | None:
    """Return the unit key of the fork branch ``experiment/<key>[-<kind>[-<time>]]``, or ``None``.

    The key must name one unit, so it holds exactly one layer part (``-L3-``). A follow-up's
    branch ends in the draw's time (``draw_steps.claim_branch``, #6066), which goes first.
    """
    from openinterpretability.planner import SKILLS  # here, because the planner imports this module

    if not FORK_CLAIM.match(branch):
        return None
    key = re.sub(r"-\d{10}$", "", branch.removeprefix("experiment/"))  # the draw's time
    for kind in SKILLS:
        if key.endswith(f"-{kind}"):
            key = key.removesuffix(f"-{kind}")
            break
    return ForkClaim(key) if len(re.findall(r"-L\d+-", key)) == 1 else None


def open_pr_claims() -> list[str]:
    """What open PRs claim: text that names the units they work on.

    A PR from this repository claims by its title and its branch name. A batch PR from
    this repository, on a ``batch/`` branch, also claims each unit that its body names.
    A PR from a fork claims only by a branch named ``experiment/<key>``, so it claims at
    most one unit.
    Its claim is a :class:`ForkClaim`, which :func:`claimed` compares by equality.
    Anyone can open a fork PR, and free text could name many units and so bias the draw.
    The list is empty if `gh` is unavailable.
    """
    if not shutil.which("gh"):
        return []
    try:
        out = subprocess.run(
            [
                "gh",
                "pr",
                "list",
                "--state",
                "open",
                "--limit",
                "200",
                "--json",
                "title,headRefName,isCrossRepository,body",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    claims = []
    for pr in json.loads(out):
        if not pr.get("isCrossRepository", True):
            body = pr.get("body", "") if pr["headRefName"].startswith(BATCH_PREFIX) else ""
            claims.append(f"{pr['title']} {pr['headRefName']} {body}".rstrip())
        elif fork_claim := _fork_claim(pr["headRefName"]):
            claims.append(fork_claim)
    return claims


def branch_claims() -> list[str]:
    """What the claim branches on origin claim: each branch's name, ``claim/experiment/<key>``.

    Only people with write access can push to origin, so the names are trusted as this
    repository's PR titles are.

    Returns:
        The branch names. The list is empty if git fails.
    """
    try:
        out = subprocess.run(
            ["git", "ls-remote", "origin", f"refs/heads/{CLAIM_PREFIX}*"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return [line.split("refs/heads/", 1)[1] for line in out.splitlines() if "refs/heads/" in line]


def unit_claims() -> list[str]:
    """What open PRs and claim branches claim, for the planner's draws.

    Returns:
        :func:`open_pr_claims`, then :func:`branch_claims`.
    """
    return open_pr_claims() + branch_claims()

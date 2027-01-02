"""What open pull requests and claim branches claim: the units they work on.

The planner gives a claimed unit less weight, so that two PRs rarely study one unit.
:func:`open_pr_claims` reads the PRs, and :func:`branch_claims` the branches by which a
batching loop claims a unit without a PR (#8213). :func:`unit_claims` gives both.
"""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

FORK_CLAIM = re.compile(r"^experiment/[A-Za-z0-9._-]+$")
"""The branch name by which a PR from a fork claims one unit."""

CLAIM_PREFIX = "claim/experiment/"
"""The branches by which a batching loop claims a unit without a PR (``loop_batch``, #8213)."""

LOCK_PREFIX = "claim/draw/"
"""The branches by which a draw locks its priority unit until its claim (#8703)."""

LOCK_HOURS = 2  # a lock this old belongs to a draw that stopped before its claim

BATCH_PREFIX = "batch/"
"""The branches of batch PRs, whose body names the units they claim (``loop_batch``)."""


class ForkClaim(str):
    """The one unit key that a PR from a fork claims. It matches only an equal key."""

    __slots__ = ()


# The most open PRs read for claims. Past it, gh drops the oldest, and their claims go
# unseen (#10792): one afternoon had more than 300 open PRs.
OPEN_PR_LIMIT = 1000


def claimed(key: str, claims: Sequence[str]) -> bool:
    """Return whether an open PR in ``claims`` claims the unit key or slug ``key``.

    A PR from this repository claims each key that its text contains. A
    :class:`ForkClaim` claims only the key that is equal to it.

    Args:
        key: The branch-safe claim key or unit slug to check.
        claims: Claim texts and :class:`ForkClaim` entries from open PRs or branches.

    Returns:
        True when at least one entry in ``claims`` matches ``key``.

    Examples:
        >>> claimed("gpt2-L0-N1-positive", ["Audit gpt2-L0-N1-positive"])
        True
        >>> claimed("gpt2-L0-N1-positive", [ForkClaim("gpt2-L0-N1-negative")])
        False
    """
    return any(key == c if isinstance(c, ForkClaim) else key in c for c in claims)


def _fork_claim(branch: str) -> ForkClaim | None:
    """Return the unit key of the fork branch ``experiment/<key>[-<kind>[-<time>]]``, or ``None``.

    The key must name one unit, so it holds exactly one layer part (``-L3-``). A follow-up's
    branch ends in the draw's time (``draw_steps.claim_branch``, #6066), which goes first.

    Args:
        branch: The head branch name of a cross-repository pull request.
    """
    from openinterpretability.planning.planner import (
        SKILLS,  # here, because the planner imports this module
    )

    if not FORK_CLAIM.match(branch):
        return None
    key = re.sub(r"-\d{10}$", "", branch.removeprefix("experiment/"))  # the draw's time
    for kind in SKILLS:
        if key.endswith(f"-{kind}"):
            key = key.removesuffix(f"-{kind}")
            break
    return ForkClaim(key) if len(re.findall(r"-L\d+-", key)) == 1 else None


def _open_prs_json() -> str:
    """Return the JSON of the open PRs from `gh pr list`. One failed run is tried again.

    Returns:
        `gh`'s output: each open PR's title, head branch, fork flag and body.

    Raises:
        ConnectionError: When `gh pr list` fails two times. Its text holds
            :data:`~openinterpretability.loops.rate_limits.GITHUB_UNAVAILABLE`, so the loop
            waits as for a network error (#12446).
    """
    from openinterpretability.loops.rate_limits import GITHUB_UNAVAILABLE

    args = ["gh", "pr", "list", "--state", "open", "--limit", str(OPEN_PR_LIMIT),
            "--json", "title,headRefName,isCrossRepository,body"]  # fmt: skip
    for _ in range(2):  # one retry: a large query can fail once with HTTP 504 (#12446)
        try:
            return subprocess.run(args, check=True, capture_output=True, text=True,
                                  timeout=30).stdout  # fmt: skip
        except (subprocess.SubprocessError, OSError) as exc:
            error = exc
    stderr = getattr(error, "stderr", None)  # gh's message, such as "HTTP 504"
    reason = stderr.strip() if isinstance(stderr, str) and stderr.strip() else str(error)
    raise ConnectionError(
        f"{GITHUB_UNAVAILABLE}: could not list open pull requests (#12446): {reason}"
    ) from error


def open_pr_claims() -> list[str]:
    """What open PRs claim: text that names the units they work on.

    A PR from this repository claims by its title and its branch name. A batch PR from
    this repository, on a ``batch/`` branch, also claims each unit that its body names.
    A PR from a fork claims only by a branch named ``experiment/<key>``, so it claims at
    most one unit.
    Its claim is a :class:`ForkClaim`, which :func:`claimed` compares by equality.
    Anyone can open a fork PR, and free text could name many units and so bias the draw.
    Delegates to :func:`_open_prs_json`, which raises ``ConnectionError`` when `gh pr list`
    fails two times so a draw stops instead of taking a claimed unit.

    Returns:
        The claims. The list is empty when `gh` is not installed.
    """
    if not shutil.which("gh"):
        return []
    out = _open_prs_json()
    claims = []
    # Restrict fork PRs to one validated branch key so untrusted PR text cannot bias draws.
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


def _git(*args: str, date: datetime | None = None) -> str:
    """Run git and return its output, stripped. A failure raises ``CalledProcessError``.

    Args:
        *args: git's arguments.
        date: The time that a new commit carries, or None for the clock's.

    Returns:
        git's output.
    """
    env = None
    if date is not None:  # the lock's commit carries the draw's time
        import os

        env = {**os.environ, "GIT_COMMITTER_DATE": date.isoformat()}
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True,
                          timeout=30, input="", env=env).stdout.strip()  # fmt: skip


def _pushed(sha: str, ref: str, lease: str | None = None) -> bool:
    """Return whether origin's ``ref`` now holds ``sha``. With ``lease``, only in its place.

    Args:
        sha: The commit to push.
        ref: The branch's full name on origin.
        lease: The commit that ``ref`` must hold for the push to replace it, or None to
            push only when ``ref`` is not there.

    Returns:
        True when the push succeeded.
    """
    force = [f"--force-with-lease={ref}:{lease}"] if lease else []
    try:
        _git("push", "-q", *force, "origin", f"{sha}:{ref}")
    except subprocess.SubprocessError:
        return False
    return True


def take_lock(key: str, now: datetime | None = None, hours: float = LOCK_HOURS) -> bool:
    """Lock the unit ``key`` for this draw, with the branch ``claim/draw/<key>`` on origin.

    A lock that is more than ``hours`` old is replaced. When git fails before the lock is
    pushed, for example with no network, the draw goes on unlocked, as before #8703.

    Args:
        key: The unit's claim key.
        now: The draw's time, by default the clock's.
        hours: The age after which another draw's lock counts as abandoned.

    Returns:
        False when another draw holds the lock, else True.
    """
    now = now or datetime.now(UTC)
    ref = f"refs/heads/{LOCK_PREFIX}{key}"
    try:
        tree = _git("mktree")
        sha = _git("commit-tree", tree, "-m", f"Lock {key}", date=now)
        if _pushed(sha, ref):
            return True
        held = _git("ls-remote", "origin", ref).split()
        if not held:
            return True  # the push failed for another reason
        _git("fetch", "-q", "origin", ref)
        when = datetime.fromtimestamp(int(_git("log", "-1", "--format=%ct", held[0])), UTC)
    except subprocess.SubprocessError:
        return True
    return now - when > timedelta(hours=hours) and _pushed(sha, ref, lease=held[0])


def lock_unclaimed(key: str) -> bool:
    """Lock the unit ``key`` for this draw (:func:`take_lock`), unless a claim came meanwhile.

    A draw reads the claims first, and then loads the registry for up to a minute. Another
    draw can claim the unit and release its lock in that time. So the claims are read again
    once this draw holds the lock (#9985).

    Args:
        key: The unit's claim key.

    Returns:
        False when another draw holds the lock or has claimed the unit, else True.
    """
    if not take_lock(key):
        return False
    if claimed(key, unit_claims()):
        release_lock(key)
        return False
    return True


def release_lock(key: str) -> None:
    """Remove the lock of the unit ``key`` (:func:`take_lock`), if origin has it.

    Args:
        key: The unit's claim key.
    """
    # With no lock or no network, nothing happens: a lock expires by itself.
    with contextlib.suppress(subprocess.SubprocessError):
        _git("push", "-q", "origin", "--delete", f"{LOCK_PREFIX}{key}")

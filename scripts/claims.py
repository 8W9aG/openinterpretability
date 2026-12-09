"""Claim work with git branches, so that several agents can work at once (#6725).

A claim is a branch ``claim/<key>`` on the remote, with one empty commit that names the
agent. GitHub refuses a push to a branch that holds another commit, so of two agents that
claim one key, only one push succeeds. ``scripts/issue_state.py`` uses these helpers for
``--claim``, ``--claim-release``, ``--unclaim`` and ``--whoami``. A claim lapses after a day
with no progress update, and another agent can then replace it. ``scripts/claim_expiry.py``
does this for issues (#9630), and ``scripts/release_claim.py`` for releases (#9898).
"""

from __future__ import annotations

import hashlib
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repository, for labinacan
from labinacan.config import env, use  # noqa: E402

use(Path(__file__).resolve().parents[1] / "pyproject.toml")  # this repository's values (#6629)

# Claims are branches under this prefix (#6725). CI runs on pushes to main only, so a
# claim starts no workflow.
CLAIM_PREFIX = "claim/"
# The exit code of a claim that another agent holds.
CLAIMED = 3
# Overrides the agent ID that agent_id derives from the checkout.
AGENT_ENV = env("AGENT")
# The file in a checkout's git directory that keeps its agent ID (#7221).
ID_FILE = "agent-id"


def agent_id(cwd: str | None = None) -> str:
    """This agent's ID: :data:`AGENT_ENV` (``$<prefix>_AGENT``), else the checkout's stored ID.

    Each agent works in its own checkout (docs/development.md, *Several agents at once*),
    so the checkout names the agent. The first call makes the ID from a hash of the host
    name and the checkout's path, which keeps both private. It stores the ID in
    :data:`ID_FILE` in the checkout's own git directory, which git never commits. Later
    calls read that file, so a new host name does not change the ID (#7221).

    Args:
        cwd: A directory in the checkout. None means the current directory.

    Returns:
        The ID, for example ``agent-3f9a1c2b``.
    """
    if os.environ.get(AGENT_ENV):
        return os.environ[AGENT_ENV]
    stored = Path(git(["rev-parse", "--absolute-git-dir"], cwd).stdout.strip()) / ID_FILE
    if stored.is_file() and (found := stored.read_text(encoding="utf-8").strip()):
        return found
    top = git(["rev-parse", "--show-toplevel"], cwd).stdout.strip()
    digest = hashlib.sha256(f"{socket.gethostname()}:{top}".encode()).hexdigest()
    stored.write_text(f"agent-{digest[:8]}\n", encoding="utf-8")
    return f"agent-{digest[:8]}"


def git(args: list[str], cwd: str | None = None, check: bool = True):
    """Run ``git`` with ``args`` in ``cwd``, with empty input.

    Args:
        args: The git arguments, without ``git``.
        cwd: The directory to run in. None means the current directory.
        check: Raise when git exits with an error.

    Returns:
        The completed process, with its output as text.
    """
    return subprocess.run(
        ["git", *args], cwd=cwd, input="", capture_output=True, text=True, check=check
    )


def claim_branch(key: str) -> str:
    """The claim branch of ``key``.

    Args:
        key: ``issue-<N>``, ``issue-<N>-reply-<time>`` or ``release-after-<tag>``.

    Returns:
        The branch name, without ``refs/heads/``.
    """
    return f"{CLAIM_PREFIX}{key}"


def claim(
    key: str, remote: str = "origin", cwd: str | None = None, replace: str | None = None
) -> tuple[bool, str]:
    """Claim ``key`` by pushing a new commit to its claim branch on ``remote``.

    The commit has no parent and an empty tree, so the push sends no files. Its message
    names the agent and the time, so no two claims make the same commit. A branch that
    exists already holds another commit, so the push is not a fast-forward and the
    remote refuses it. That refusal is atomic: of two agents, only one wins.

    ``replace`` takes over a lapsed claim (#9630). The push then replaces the branch only
    while the branch still holds that commit, so of two agents, only one wins here too.

    Args:
        key: What to claim, for example ``issue-3371``.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.
        replace: The lapsed claim's commit, or ``""`` when the branch must not exist. None
            never replaces a claim.

    Returns:
        True and the branch when this agent now holds the claim. False and the holder's
        claim message when another agent holds it.

    Raises:
        RuntimeError: When the push fails and no claim branch exists, for example
            because the remote can't be reached.
    """
    branch = claim_branch(key)
    when = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    message = f"Claim {key} by {agent_id(cwd)} at {when} ({time.time_ns()})"
    tree = git(["hash-object", "-t", "tree", "-w", "--stdin"], cwd).stdout.strip()
    commit = git(["commit-tree", tree, "-m", message], cwd).stdout.strip()
    ref = f"refs/heads/{branch}"
    lease = [] if replace is None else [f"--force-with-lease={ref}:{replace}"]
    pushed = git(["push", "--quiet", *lease, remote, f"{commit}:{ref}"], cwd, check=False)
    if pushed.returncode == 0:
        return True, branch
    holder = claim_holder(key, remote, cwd)
    if holder is None:
        raise RuntimeError(f"could not push {branch}: {pushed.stderr.strip()}")
    return False, holder


def claim_holder(key: str, remote: str = "origin", cwd: str | None = None) -> str | None:
    """The message of the claim on ``key`` that ``remote`` holds.

    Args:
        key: What was claimed, for example ``issue-3371``.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        The claim commit's message. None when there is no claim, or when ``remote``
        can't be read.
    """
    ref = f"refs/heads/{claim_branch(key)}"
    listed = git(["ls-remote", remote, ref], cwd, check=False)
    if listed.returncode != 0 or not listed.stdout.strip():
        return None
    git(["fetch", "--quiet", remote, ref], cwd)
    return git(["log", "-1", "--format=%s", "FETCH_HEAD"], cwd).stdout.strip()


def read_claims(
    pattern: str, remote: str = "origin", cwd: str | None = None
) -> dict[str, tuple[str, str]]:
    """The claims on ``remote`` whose key matches ``pattern``.

    Args:
        pattern: A claim key, or a glob such as ``issue-*``.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        The commit and the message of each claim, by claim key.
    """
    head = f"refs/heads/{CLAIM_PREFIX}"
    listed = git(["ls-remote", remote, f"{head}{pattern}"], cwd).stdout.split()
    refs = list(zip(listed[::2], listed[1::2], strict=True))
    if refs:
        git(["fetch", "--quiet", remote, *(ref for _, ref in refs)], cwd)
    return {
        ref.removeprefix(head): (sha, git(["log", "-1", "--format=%s", sha], cwd).stdout.strip())
        for sha, ref in refs
    }


def issue_claims(
    remote: str = "origin", cwd: str | None = None
) -> dict[int, dict[str, tuple[str, str]]]:
    """Every claim on an issue that ``remote`` holds, reply claims too.

    Args:
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        For each issue number, the commit and the message of each claim, by claim key
        (``issue-<N>`` or ``issue-<N>-reply-<time>``).
    """
    found: dict[int, dict[str, tuple[str, str]]] = {}
    for key, held in read_claims("issue-*", remote, cwd).items():
        if re.fullmatch(r"issue-\d+(-reply-\w+)?", key):
            found.setdefault(int(key.split("-")[1]), {})[key] = held
    return found


def newest_claim(held: dict[str, tuple[str, str]]) -> str:
    """The message of the newest claim on one issue, which is the claim that holds it (#8783).

    Args:
        held: The issue's claims, as :func:`issue_claims` gives them.

    Returns:
        The claim commit's message. Empty when the issue has no claim.

    Examples:
        >>> newest_claim({"issue-3": ("a", "Claim (1)"), "issue-3-reply-T": ("b", "Claim (2)")})
        'Claim (2)'
        >>> newest_claim({})
        ''
    """
    return max((message for _, message in held.values()), key=claim_time, default="")


def own_claims(remote: str = "origin", cwd: str | None = None) -> list[int]:
    """The issues whose claim on ``remote`` this agent holds, oldest number first (#7221).

    An issue is this agent's when the message of its ``claim/issue-<N>`` branch names
    :func:`agent_id`. An agent that resumes an issue after a reply pushes a newer
    ``claim/issue-<N>-reply-<time>`` branch. The newest claim on the issue holds it, so
    the issue is left out when that claim names another agent (#8783).

    Args:
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        The issue numbers. A lapsed claim counts too (``claim_expiry.lapsed``).
    """
    me = f" by {agent_id(cwd)} at "
    return sorted(
        number
        for number, held in issue_claims(remote, cwd).items()
        if me in held.get(f"issue-{number}", ("", ""))[1] and me in newest_claim(held)
    )


def claim_time(message: str) -> int:
    """The time of a claim, in nanoseconds, from the end of its commit message.

    Args:
        message: The claim commit's message, as :func:`claim` writes it.

    Returns:
        The nanoseconds since the epoch. 0 when the message has no time.

    Examples:
        >>> claim_time("Claim issue-3 by agent-1 at 2026-12-03T05:25:00Z (1764739500000000001)")
        1764739500000000001
        >>> claim_time("something else")
        0
    """
    match = re.search(r"\((\d+)\)\s*$", message)
    return int(match[1]) if match else 0


def unclaim(number: str, remote: str = "origin", cwd: str | None = None) -> list[str]:
    """Delete every claim branch of issue ``number`` on ``remote``, reply claims too.

    Args:
        number: The issue's number.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        The branches that were deleted.
    """
    base = f"refs/heads/{claim_branch(f'issue-{number}')}"
    listed = git(["ls-remote", remote, base, f"{base}-reply-*"], cwd).stdout.split()
    refs = [r for r in listed[1::2] if r == base or r.startswith(f"{base}-reply-")]
    if refs:
        git(["push", "--quiet", remote, *(f":{r}" for r in refs)], cwd)
    return [r.removeprefix("refs/heads/") for r in refs]


def reply_key(number: str, reply: str | None) -> str:
    """The claim key of issue ``number``, or of the resume after one reply.

    Args:
        number: The issue's number.
        reply: The reply's time, for example ``20261124T194025Z``. None claims the issue.

    Returns:
        ``issue-<number>``, or ``issue-<number>-reply-<reply>``.

    Raises:
        ValueError: When ``reply`` has a character other than a letter or a digit.
    """
    if reply is None:
        return f"issue-{number}"
    if not re.fullmatch(r"[0-9A-Za-z]+", reply):
        raise ValueError(f"a reply time is letters and digits only (20261124T194025Z): {reply!r}")
    return f"issue-{number}-reply-{reply}"

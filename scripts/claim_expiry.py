"""Decide when an agent's claim on an issue lapses, and take over a lapsed claim (#9630).

An agent posts a progress update on its issue at least once per hour (the ``work-an-issue``
skill). Its claim lapses when :data:`LAPSE_HOURS` pass with no update, counted from the claim
when there is none. Then any agent can claim the issue and continue from the last update.

A progress update is a comment from the maintainer's login, which agents share. It starts
with a bold marker and the ID of the agent that holds the claim, for example
``**Progress** (agent agent-3f9a1c2b)``. A pull request that names the issue also renews the
claim when it merges or, while it is open, when it changes (#12477). It must come from the
maintainer's login and this repository, and say ``Part of #N`` or ``Closes #N``. Some work
lands only as such pull requests, for example an automatic re-plan. No other comment renews
the claim, and no change of a label or a state does. A release claim lapses by the same rule,
with its updates on the release issue (``scripts/release_claim.py``, #9898).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from claims import claim, claim_time, issue_claims, newest_claim  # noqa: E402

# A claim lapses after this many hours with no progress update. The maintainer chose it (#9630).
LAPSE_HOURS = 24
LAPSE_NS = LAPSE_HOURS * 3600 * 10**9
# The start of an agent's comment: a bold marker, then its ID. Some comments leave out "agent ".
UPDATE = re.compile(r"\s*\*\*[^*\n]+\*\*:?\s*\((?:agent )?(?P<agent>[^)\n]+)\)")
# The start of an agent's comment that holds its issue until a day, for example
# "**Waiting until 2026-12-16** (agent agent-a)". The day is read in UTC (#13327).
WAITING = re.compile(r"\s*\*\*Waiting until (?P<day>\d{4}-\d{2}-\d{2})\*\*")
# How a pull request's body names the issue that it works on. The number is put in with format.
NAMES_ISSUE = r"\b(?:part of|closes|fixes|resolves) #{number}\b"
# The most pull requests that pr_activity reads. The newest come first.
PR_LIMIT = 30


def issue_comments(repo: str, number: int | str) -> list[dict]:
    """The issue's comments, oldest first.

    Args:
        repo: The repository, as ``owner/name``.
        number: The issue's number.

    Returns:
        The comments, as ``gh issue view --json comments`` gives them.
    """
    out = subprocess.run(["gh", "issue", "view", str(number), "--repo", repo, "--json",
                          "comments"], capture_output=True, text=True, check=True)  # fmt: skip
    return json.loads(out.stdout)["comments"]


def pr_times(pulls: list[dict], number: int | str, maintainer: str) -> list[str]:
    """The times at which the maintainer's pull requests for issue ``number`` last made progress.

    Args:
        pulls: Pull requests, as ``gh pr list --json`` gives them with ``author``, ``body``,
            ``isCrossRepository``, ``state``, ``mergedAt`` and ``updatedAt``.
        number: The issue's number.
        maintainer: The login that agents post from. Anyone else's pull request is left out.

    Returns:
        ``mergedAt`` of each merged pull request, and ``updatedAt`` of each open one, as ISO
        times. A pull request that closed without a merge gives no time.

    Examples:
        >>> pr = {"author": {"login": "m"}, "body": "Part of #7.", "isCrossRepository": False,
        ...       "state": "MERGED", "mergedAt": "T1", "updatedAt": "T2"}
        >>> pr_times([pr, pr | {"state": "OPEN"}, pr | {"state": "CLOSED"}], 7, "m")
        ['T1', 'T2']
        >>> pr_times([pr | {"body": "Part of #70."}, pr | {"author": {"login": "x"}}], 7, "m")
        []
    """
    names = re.compile(NAMES_ISSUE.format(number=number), re.IGNORECASE)
    out = []
    for pull in pulls:
        own = (pull.get("author") or {}).get("login") == maintainer
        if not own or pull.get("isCrossRepository") or not names.search(pull.get("body") or ""):
            continue
        when = {"MERGED": pull.get("mergedAt"), "OPEN": pull.get("updatedAt")}.get(pull["state"])
        if when:
            out.append(when)
    return out


def pr_activity(repo: str, number: int | str, maintainer: str) -> list[str]:
    """The times at which the maintainer's pull requests for issue ``number`` made progress.

    Args:
        repo: The repository, as ``owner/name``.
        number: The issue's number.
        maintainer: The login whose pull requests count (agents share it).

    Returns:
        The times, from :func:`pr_times`, of the :data:`PR_LIMIT` newest pull requests whose
        body has the number.
    """
    out = subprocess.run(["gh", "pr", "list", "--repo", repo, "--state", "all", "--search",
                          f"{number} in:body sort:updated-desc", "--limit", str(PR_LIMIT),
                          "--json", "author,body,isCrossRepository,state,mergedAt,updatedAt"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    return pr_times(json.loads(out.stdout), number, maintainer)


def updates(comments: list[dict], maintainer: str, agent: str | None = None) -> list[dict]:
    """The progress updates among ``comments``, in the same order.

    Args:
        comments: The issue's comments, with ``author`` and ``body``.
        maintainer: The login that agents post from. Anyone else's comment is left out.
        agent: Keep only this agent's updates. None keeps every agent's.

    Returns:
        The comments that are progress updates.

    Examples:
        >>> def said(login, body):
        ...     return {"author": {"login": login}, "body": body}
        >>> thread = [said("m", "**Plan** (agent a-1)"), said("m", "Go on (agent a-1)"),
        ...           said("x", "**Progress** (agent a-1)"), said("m", "**Plan** (agent a-2)")]
        >>> [c["body"] for c in updates(thread, "m")]
        ['**Plan** (agent a-1)', '**Plan** (agent a-2)']
        >>> len(updates(thread, "m", "a-1"))
        1
    """
    out = []
    for comment in comments:
        match = UPDATE.match(comment["body"])
        if (comment.get("author") or {}).get("login") != maintainer or not match:
            continue
        if agent is None or match["agent"] == agent:
            out.append(comment)
    return out


def waiting_day(body: str) -> str | None:
    """The day for which a comment holds its issue, when it starts with :data:`WAITING`.

    Args:
        body: The comment's text.

    Returns:
        The day as an ISO time at 00:00 UTC, or None when the comment is not a wait or its
        day is not a real date.

    Examples:
        >>> waiting_day("**Waiting until 2026-12-16** (agent a-1): the deprecation")
        '2026-12-16T00:00:00Z'
        >>> waiting_day("**Progress** (agent a-1)"), waiting_day("**Waiting until 2026-02-30**")
        (None, None)
    """
    match = WAITING.match(body)
    if not match:
        return None
    try:
        datetime.strptime(match["day"], "%Y-%m-%d")
    except ValueError:
        return None
    return f"{match['day']}T00:00:00Z"


def lapsed(
    message: str,
    comments: list[dict],
    maintainer: str,
    now: int | None = None,
    activity: list[str] = (),
) -> bool:
    """Whether the claim with ``message`` has lapsed.

    Args:
        message: The claim commit's message, from ``claims.newest_claim``.
        comments: The issue's comments, with ``author``, ``body`` and ``createdAt``.
        maintainer: The login that agents post from.
        now: The time, in nanoseconds since the epoch. None means the current time.
        activity: More times of progress, as ISO times, such as :func:`pr_activity` gives.

    Returns:
        True when :data:`LAPSE_HOURS` or more have passed since the latest of the claim, its
        agent's last update and the times in ``activity``. The day of an update that waits
        (:func:`waiting_day`) also counts, so the claim holds until that day and for
        :data:`LAPSE_HOURS` after it (#13327). False when the message names no agent or no
        time, because the age of such a claim is not known.
    """
    holder = re.search(r" by (.+) at \d{4}-", message)
    last = claim_time(message)
    if not holder or not last:
        return False
    own = updates(comments, maintainer, holder[1])
    days = [day for u in own if (day := waiting_day(u["body"]))]
    times = [u["createdAt"] for u in own] + days + list(activity)
    for when in times:
        posted = datetime.fromisoformat(when.replace("Z", "+00:00"))
        last = max(last, int(posted.timestamp()) * 10**9)
    return (time.time_ns() if now is None else now) - last >= LAPSE_NS


def take_over(
    number: str,
    key: str,
    comments: list[dict],
    maintainer: str,
    remote: str = "origin",
    cwd: str | None = None,
    activity: list[str] = (),
) -> tuple[bool, str]:
    """Replace the claim ``key`` on issue ``number``, if the claim that holds the issue lapsed.

    Args:
        number: The issue's number.
        key: The claim to take, from ``claims.reply_key``.
        comments: The issue's comments, oldest first.
        maintainer: The login that agents post from.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.
        activity: More times of progress on the issue, from :func:`pr_activity`.

    Returns:
        True and the branch when this agent now holds the claim. False and the holder's
        claim message when the claim still holds, or when another agent replaced it first.
    """
    held = issue_claims(remote, cwd).get(int(number), {})
    message = newest_claim(held)
    if held and not lapsed(message, comments, maintainer, activity=activity):
        return False, message
    return claim(key, remote, cwd, replace=held.get(key, ("", ""))[0])

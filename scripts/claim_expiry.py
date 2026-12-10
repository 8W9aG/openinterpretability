"""Decide when an agent's claim on an issue lapses, and take over a lapsed claim (#9630).

An agent posts a progress update on its issue at least once per hour (the ``work-an-issue``
skill). Its claim lapses when :data:`LAPSE_HOURS` pass with no update, counted from the claim
when there is none. Then any agent can claim the issue and continue from the last update.

A progress update is a comment from the maintainer's login, which agents share. It starts
with a bold marker and the ID of the agent that holds the claim, for example
``**Progress** (agent agent-3f9a1c2b)``. No other comment renews the claim, and no change
of a label or a state does. A release claim lapses by the same rule, with its updates on the
release issue (``scripts/release_claim.py``, #9898).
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


def lapsed(message: str, comments: list[dict], maintainer: str, now: int | None = None) -> bool:
    """Whether the claim with ``message`` has lapsed.

    Args:
        message: The claim commit's message, from ``claims.newest_claim``.
        comments: The issue's comments, with ``author``, ``body`` and ``createdAt``.
        maintainer: The login that agents post from.
        now: The time, in nanoseconds since the epoch. None means the current time.

    Returns:
        True when :data:`LAPSE_HOURS` or more have passed since the later of the claim and
        its agent's last update. False when the message names no agent or no time, because
        the age of such a claim is not known.
    """
    holder = re.search(r" by (.+) at \d{4}-", message)
    last = claim_time(message)
    if not holder or not last:
        return False
    for update in updates(comments, maintainer, holder[1]):
        posted = datetime.fromisoformat(update["createdAt"].replace("Z", "+00:00"))
        last = max(last, int(posted.timestamp()) * 10**9)
    return (time.time_ns() if now is None else now) - last >= LAPSE_NS


def take_over(
    number: str,
    key: str,
    comments: list[dict],
    maintainer: str,
    remote: str = "origin",
    cwd: str | None = None,
) -> tuple[bool, str]:
    """Replace the claim ``key`` on issue ``number``, if the claim that holds the issue lapsed.

    Args:
        number: The issue's number.
        key: The claim to take, from ``claims.reply_key``.
        comments: The issue's comments, oldest first.
        maintainer: The login that agents post from.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        True and the branch when this agent now holds the claim. False and the holder's
        claim message when the claim still holds, or when another agent replaced it first.
    """
    held = issue_claims(remote, cwd).get(int(number), {})
    message = newest_claim(held)
    if held and not lapsed(message, comments, maintainer):
        return False, message
    return claim(key, remote, cwd, replace=held.get(key, ("", ""))[0])

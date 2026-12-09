"""Claim the next release, and take over a release claim that has lapsed (#6725, #9898).

A release has no issue of its own, so its claim had no place for progress updates and never
lapsed. Now the agent that claims a release gets a release issue: an open issue with the title
of :func:`release_title`. It posts its progress there, and closes the issue when the release is
published and checked (the ``release`` skill). The claim lapses by the rule for issues
(``scripts/claim_expiry.py``). ``scripts/issue_state.py --claim-release`` calls this module.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from claim_expiry import LAPSE_HOURS, issue_comments, lapsed, updates  # noqa: E402
from claims import CLAIMED, agent_id, claim, read_claims  # noqa: E402
from labinacan.config import config  # noqa: E402  (claims points it at this repository)

REPO = config().repo
MAINTAINER = config().maintainer
TITLE = "Release after "
LABELS = ("area: housekeeping", "priority: high")
BODY = """The agent that cuts the release after {tag} posts its progress here (#9898).

Its claim is the branch `claim/release-after-{tag}`. The claim lapses after {hours} hours with no
progress update, and another agent can then continue from the last one. Claim the release with
`python3 scripts/issue_state.py --claim-release {tag}`, not with `--claim`."""


def release_title(tag: str) -> str:
    """The title of the issue that holds the progress of the release after ``tag``.

    Args:
        tag: The last release's tag.

    Returns:
        The title.

    Examples:
        >>> release_title("v0.5.0")
        'Release after v0.5.0'
    """
    return f"{TITLE}{tag}"


def is_release_issue(issue: dict) -> bool:
    """Whether ``issue`` holds a release's progress, so that no agent works it as an issue.

    Args:
        issue: The issue, with its ``title``.

    Returns:
        True when the title is one that :func:`release_title` makes.

    Examples:
        >>> is_release_issue({"title": "Release after v0.5.0"})
        True
        >>> is_release_issue({"title": "Release after v0.5.0 is stuck"})
        False
    """
    return re.fullmatch(rf"{TITLE}v\S+", issue.get("title", "")) is not None


def find_issue(tag: str) -> str | None:
    """The number of the open release issue after ``tag``.

    Anyone can open an issue with this title, so only the maintainer's login counts. Agents
    open issues from that login.

    Args:
        tag: The last release's tag.

    Returns:
        The oldest such issue's number, or None when there is none.
    """
    out = subprocess.run(["gh", "issue", "list", "--repo", REPO, "--author", MAINTAINER,
                          "--state", "open", "--limit", "1000", "--json", "number,title"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    found = [i["number"] for i in json.loads(out.stdout) if i["title"] == release_title(tag)]
    return str(min(found)) if found else None


def open_issue(tag: str) -> str:
    """Open the release issue after ``tag``.

    Args:
        tag: The last release's tag.

    Returns:
        The new issue's number.
    """
    flags = [part for label in LABELS for part in ("--label", label)]
    out = subprocess.run(["gh", "issue", "create", "--repo", REPO, "--title", release_title(tag),
                          "--body", BODY.format(tag=tag, hours=LAPSE_HOURS), *flags],
                         capture_output=True, text=True, check=True)  # fmt: skip
    return out.stdout.strip().rsplit("/", 1)[1]


def take_over_release(
    key: str, comments: list[dict], remote: str = "origin", cwd: str | None = None
) -> tuple[bool, str]:
    """Replace the release claim ``key``, if it has lapsed.

    Args:
        key: The claim, ``release-after-<tag>``.
        comments: The release issue's comments, oldest first. Empty when there is no issue.
        remote: The git remote that holds the claims.
        cwd: A directory in the checkout.

    Returns:
        True and the branch when this agent now holds the claim. False and the holder's claim
        message when the claim still holds, or when another agent replaced it first.
    """
    commit, message = read_claims(key, remote, cwd).get(key, ("", ""))
    if commit and not lapsed(message, comments, MAINTAINER):
        return False, message
    return claim(key, remote, cwd, replace=commit)


def claim_release(tag: str) -> int:
    """Claim the release that follows ``tag``, and print the issue for its progress updates.

    The issue is opened only after the claim is won, so two agents never open two.

    Args:
        tag: The last release's tag, for example ``v0.5.0``.

    Returns:
        The exit code: 0 when claimed, 3 when another agent has it.
    """
    key = f"release-after-{tag}"
    won, detail = claim(key)
    number = find_issue(tag)
    if not won:
        comments = issue_comments(REPO, number) if number else []
        won, detail = take_over_release(key, comments)
        if won:
            last = [c["url"] for c in updates(comments, MAINTAINER)[-1:]]
            print("The earlier claim lapsed. Continue from its last progress update:",
                  *last or ["none was posted"])  # fmt: skip
    if not won:
        print(f"The release after {tag} is claimed by another agent ({detail}). Work an issue.")
        return CLAIMED
    print(f"Release after {tag}: claimed as {detail} by {agent_id()}")
    number = number or open_issue(tag)
    print(f"Comment on #{number} at least once per hour, starting with **Progress** (agent"
          f" {agent_id()}): what is done, what comes next and any blocker. The claim lapses"
          f" after {LAPSE_HOURS} hours with no update.")  # fmt: skip
    return 0

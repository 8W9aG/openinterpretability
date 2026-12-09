"""Claim the next release, and take over a release claim that has lapsed (#6725, #9898).

A release has no issue of its own, so its claim had no place for progress updates and never
lapsed. Now the agent that claims a release gets a release issue: an open issue with the title
of :func:`release_title`. It posts its progress there, and closes the issue when the release is
published and checked (the ``release`` skill). The claim lapses by the rule for issues
(``scripts/claim_expiry.py``). ``scripts/issue_state.py --claim-release`` calls this module.

The release issue is also the release's ticket in Linear (#9927). The claim sets it In
Progress. :func:`name_release` gives it the version's title, milestone and label when the
version is chosen. :func:`finish_release` closes it and sets it Released when the release is
published. The milestone is a published release, so ``scripts/linear_sync.py`` keeps it
Released.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from claim_expiry import LAPSE_HOURS, issue_comments, lapsed, updates  # noqa: E402
from claims import CLAIMED, agent_id, claim, read_claims  # noqa: E402
from labinacan.config import config  # noqa: E402  (claims points it at this repository)

REPO = config().repo
MAINTAINER = config().maintainer
TITLE = "Release after "
# The title of the release issue once the version is chosen: "Release 0.7.2" (#9927).
VERSION_TITLE = "Release "
IN_PROGRESS = "In Progress"
# Linear makes the ticket a few seconds after the issue opens, and applies a close a few
# seconds after it. Ask this many times, this many seconds apart.
TRIES, WAIT = 12, 5
# Linear's state types of an issue that is closed.
CLOSED_TYPES = ("completed", "canceled")
LABELS = ("area: housekeeping", "priority: high")
BODY = """The agent that cuts the release after {tag} posts its progress here (#9898).

Its claim is the branch {branch}. The claim lapses after {hours} hours with no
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


def version_title(version: str) -> str:
    """The title of the release issue once the release's version is chosen (#9927).

    Args:
        version: The version, with or without a leading ``v``.

    Returns:
        The title.

    Examples:
        >>> version_title("v0.7.2"), version_title("0.7.2")
        ('Release 0.7.2', 'Release 0.7.2')
    """
    return f"{VERSION_TITLE}{version.removeprefix('v')}"


def is_release_issue(issue: dict) -> bool:
    """Whether ``issue`` holds a release's progress, so that no agent works it as an issue.

    Args:
        issue: The issue, with its ``title``.

    Returns:
        True when the title is one that :func:`release_title` or :func:`version_title` makes.

    Examples:
        >>> is_release_issue({"title": "Release after v0.5.0"})
        True
        >>> is_release_issue({"title": "Release 0.7.2"})
        True
        >>> is_release_issue({"title": "Release after v0.5.0 is stuck"})
        False
        >>> is_release_issue({"title": "Release 0.7.2 is stuck"})
        False
    """
    rule = rf"{TITLE}v\S+|{VERSION_TITLE}\d+\.\d+\.\d+\S*"
    return re.fullmatch(rule, issue.get("title", "")) is not None


def claim_branch(tag: str) -> str:
    """The release claim's branch, as the release issue's body names it.

    Args:
        tag: The last release's tag.

    Returns:
        The branch in backticks, so that ``v0.5.0`` doesn't match ``v0.5.01``.

    Examples:
        >>> claim_branch("v0.5.0")
        '`claim/release-after-v0.5.0`'
    """
    return f"`claim/release-after-{tag}`"


def find_issue(tag: str) -> str | None:
    """The number of the open release issue after ``tag``.

    The issue has the title of :func:`release_title`, or it names the claim's branch in its
    body. :func:`name_release` changes the title, so a release that resumes after the rename
    finds it by its body (#9927). Anyone can open an issue, so only the maintainer's login
    counts. Agents open issues from that login.

    Args:
        tag: The last release's tag.

    Returns:
        The oldest such issue's number, or None when there is none.
    """
    out = subprocess.run(["gh", "issue", "list", "--repo", REPO, "--author", MAINTAINER,
                          "--state", "open", "--limit", "1000", "--json", "number,title,body"],
                         capture_output=True, text=True, check=True)  # fmt: skip
    found = [
        i["number"]
        for i in json.loads(out.stdout)
        if i["title"] == release_title(tag) or claim_branch(tag) in i.get("body", "")
    ]
    return str(min(found)) if found else None


def open_issue(tag: str) -> str:
    """Open the release issue after ``tag``.

    Args:
        tag: The last release's tag.

    Returns:
        The new issue's number.
    """
    flags = [part for label in LABELS for part in ("--label", label)]
    body = BODY.format(tag=tag, branch=claim_branch(tag), hours=LAPSE_HOURS)
    out = subprocess.run(["gh", "issue", "create", "--repo", REPO, "--title", release_title(tag),
                          "--body", body, *flags],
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
    mark_started(number)
    print(f"Comment on #{number} at least once per hour, starting with **Progress** (agent"
          f" {agent_id()}): what is done, what comes next and any blocker. The claim lapses"
          f" after {LAPSE_HOURS} hours with no update.")  # fmt: skip
    return 0


def _issue_state():
    """The ``issue_state`` module, which sets Linear's states.

    ``issue_state`` imports this module, so this module imports it only when it runs.
    """
    import issue_state

    return issue_state


def mark_started(number: str, sleep: Callable[[float], None] = time.sleep) -> None:
    """Set the release issue In Progress in Linear (#9927).

    A new issue has no Linear ticket for a few seconds, so ask again while it has none.

    Args:
        number: The release issue's number.
        sleep: Waits the given number of seconds between tries.
    """
    if not os.environ.get("LINEAR_API_KEY"):
        print(f"#{number}: no LINEAR_API_KEY, so the maintainer sets it {IN_PROGRESS}")
        return
    for attempt in range(TRIES):
        done = _issue_state().set_state(number, IN_PROGRESS)
        if not done.endswith("not in Linear yet"):
            print(done)
            return
        if attempt < TRIES - 1:
            sleep(WAIT)
    print(f'{done}. Later, run: python3 scripts/issue_state.py {number} "{IN_PROGRESS}"')


def name_release(tag: str, version: str) -> int:
    """Give the release issue after ``tag`` the version's title, milestone and label (#9927).

    Args:
        tag: The last release's tag.
        version: The new release's version, with or without a leading ``v``.

    Returns:
        The exit code: 0 when renamed, 1 when there is no release issue or ``gh`` failed.
    """
    number = find_issue(tag)
    if number is None:
        print(f"No open release issue after {tag}. Claim the release first.")
        return 1
    bare = version.removeprefix("v")
    done = subprocess.run(["gh", "issue", "edit", number, "--repo", REPO, "--title",
                           version_title(bare), "--milestone", f"v{bare}", "--add-label",
                           f"release: {bare}"], check=False)  # fmt: skip
    if done.returncode == 0:
        print(f"#{number}: {version_title(bare)}, in milestone v{bare}")
    return 1 if done.returncode else 0


LINEAR_STATE = """query($u: String!) { attachmentsForURL(url: $u) {
  nodes { issue { state { type } } } } }"""


def linear_state_type(number: str) -> str | None:
    """Linear's state type of GitHub issue ``number``, such as ``started`` or ``completed``.

    Args:
        number: The GitHub issue's number.

    Returns:
        The type, or None when Linear has no ticket for the issue.
    """
    url = f"https://github.com/{REPO}/issues/{number}"
    nodes = _issue_state().linear(LINEAR_STATE, {"u": url})["attachmentsForURL"]["nodes"]
    return nodes[0]["issue"]["state"]["type"] if nodes else None


def finish_release(tag: str, version: str, sleep: Callable[[float], None] = time.sleep) -> int:
    """Close the release issue after ``tag``, then set it Released in Linear (#9927).

    Linear's integration applies the close a few seconds later, and can set the state to
    Done. So this waits until Linear shows the ticket closed, and only then sets Released.

    Args:
        tag: The last release's tag.
        version: The published release's version, with or without a leading ``v``.
        sleep: Waits the given number of seconds between tries.

    Returns:
        The exit code: 0 when closed, 1 when there is no release issue.
    """
    number = find_issue(tag)
    if number is None:
        print(f"No open release issue after {tag}.")
        return 1
    shipped = f"**Shipped** (agent {agent_id()}): v{version.removeprefix('v')} is published."
    subprocess.run(["gh", "issue", "close", number, "--repo", REPO, "--comment", shipped],
                   check=True)  # fmt: skip
    if not os.environ.get("LINEAR_API_KEY"):
        print(f"#{number}: closed. No LINEAR_API_KEY, so the maintainer sets it Released.")
        return 0
    for attempt in range(TRIES):
        if linear_state_type(number) in CLOSED_TYPES:
            break
        if attempt < TRIES - 1:
            sleep(WAIT)
    print(_issue_state().set_state(number, _issue_state().RELEASED))
    return 0

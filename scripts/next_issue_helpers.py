"""Issue ranking, comment inspection and formatting helpers for ``scripts/next_issue.py``."""

from __future__ import annotations

import re
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import issue_state  # noqa: E402
from claim_expiry import waiting_day  # noqa: E402
from release_claim import is_release_issue  # noqa: E402

PRIORITIES = {"urgent": 1, "high": 2, "medium": 3, "low": 4}  # Linear's numbering
NO_PRIORITY = 5
STARTED = ("In Progress", "In Review")
# How every agent comment starts. Most start with a bold marker, such as **Plan** or
# **Question**. The others are the merge line of the next-issue skill, the fallback line of
# issue_state.py, and the line that the Linear sync posts.
QUESTION = "**Question**"  # how an agent's question to the maintainer starts
PROGRESS = "**Progress**"  # how an agent's hourly progress note starts (#9630)
AGENT_MARKS = ("**", "Merged in #", "Working on this.", "<!-- linear-linkback")


def labels(issue: dict) -> list[str]:
    """The issue's label names.

    Args:
        issue: GitHub issue mapping containing a ``labels`` list.

    Returns:
        The list of label name strings.
    """
    return [label["name"] for label in issue.get("labels") or []]


def priority(issue: dict, linear: dict) -> int:
    """Linear's priority (1 urgent … 4 low), or the `priority:` label when Linear has none.

    Args:
        issue: GitHub issue mapping with its labels.
        linear: Linear issue metadata mapping, which may hold ``priority``.

    Returns:
        Integer priority from 1 to 4, or :data:`NO_PRIORITY` when unset.
    """
    if linear.get("priority"):
        return linear["priority"]
    named = [
        PRIORITIES[n.split(": ", 1)[1]]
        for n in labels(issue)
        if n.startswith("priority: ") and n.split(": ", 1)[1] in PRIORITIES
    ]
    return min(named, default=NO_PRIORITY)


def area(issue: dict) -> str:
    """The issue's first `area:` label, or "none".

    Args:
        issue: GitHub issue mapping with its labels.

    Returns:
        The first ``area: `` label string, or ``"none"``.
    """
    return next((n for n in labels(issue) if n.startswith("area: ")), "none")


def rank(candidates: list[dict], states: dict, served: Counter) -> list[dict]:
    """Candidates by priority, then by how little their area has been served, then age.

    The order is greedy. Each issue placed counts against its area for the ones after it.
    So a run of picks spreads across workstreams, and no one area is drained first.

    Args:
        candidates: Candidate issue mappings to order.
        states: Linear state and priority metadata keyed by issue number string.
        served: Count of issues per area already in the release.

    Returns:
        Candidate issue mappings sorted from highest to lowest rank.
    """
    served, left, ordered = Counter(served), list(candidates), []

    def key(issue: dict):
        """Return the sort key for one candidate issue.

        Args:
            issue: Candidate issue mapping to rank.
        """
        linear = states.get(str(issue["number"]), {})
        return (priority(issue, linear), served[area(issue)], issue["createdAt"])

    while left:
        best = min(left, key=key)
        ordered.append(best)
        left.remove(best)
        served[area(best)] += 1
    return ordered


def is_agent(body: str) -> bool:
    """Whether a comment is an agent's: it starts with one of :data:`AGENT_MARKS`.

    Args:
        body: Comment text to inspect.

    Returns:
        True when ``body`` starts with a known agent marker.
    """
    return body.lstrip().startswith(AGENT_MARKS)


def own(comments: list[dict]) -> list[dict]:
    """The comments the maintainer's login wrote, agents' and the maintainer's own.

    Anyone can comment on a public issue, so no one else's comment can answer a question
    or hold an issue back. Agents post as the maintainer's login, so both kinds stay.

    Args:
        comments: Issue comment mappings to filter.

    Returns:
        Comments authored by the maintainer login.
    """
    return [c for c in comments if (c.get("author") or {}).get("login") == issue_state.MAINTAINER]


def standing(comments: list[dict]) -> list[dict]:
    """The maintainer login's comments that can start or end a wait.

    A ``**Progress**`` comment only renews a claim (#9630). It does not answer a question,
    and it does not end a wait or hide a reply (#14946). So it is dropped.

    Args:
        comments: Issue comment mappings to filter.

    Returns:
        The comments from :func:`own` that do not start with :data:`PROGRESS`.

    Examples:
        >>> me = {"login": issue_state.MAINTAINER}
        >>> said = [{"author": me, "body": "**Question** A or B?"},
        ...         {"author": me, "body": "**Progress** (agent a-1) a note"}]
        >>> [c["body"][:12] for c in standing(said)]
        ['**Question**']
    """
    return [c for c in own(comments) if not c["body"].lstrip().startswith(PROGRESS)]


def waiting_answer(comments: list[dict]) -> str | None:
    """The maintainer's reply that an agent hasn't acted on yet, else ``None``.

    Only the maintainer's login's comments count, with no ``**Progress**`` comment
    (:func:`standing`). The reply is the newest of them, when it isn't an agent's and an
    agent's comment is before it.

    Args:
        comments: Issue comment mappings ordered oldest first.

    Returns:
        The reply body string, or ``None`` when no reply awaits action.
    """
    comments = standing(comments)
    if not comments or is_agent(comments[-1]["body"]):
        return None
    if not any(is_agent(c["body"]) for c in comments[:-1]):
        return None
    return comments[-1]["body"]


def asked(comments: list[dict]) -> bool:
    """Whether the newest comment of :func:`standing` is a ``**Question**``.

    An agent's ``**Progress**`` comment after the question does not end the wait (#14946).

    Args:
        comments: Issue comment mappings ordered oldest first.

    Returns:
        True when the newest comment that :func:`standing` keeps starts with :data:`QUESTION`.
    """
    comments = standing(comments)
    return bool(comments) and comments[-1]["body"].lstrip().startswith(QUESTION)


def waiting(comments: list[dict], now: datetime | None = None) -> bool:
    """Whether the newest comment of :func:`standing` holds the issue until a later day.

    Such a comment starts with ``**Waiting until YYYY-MM-DD**`` (``claim_expiry.WAITING``,
    #13327). On that day (UTC) the issue is offered again. A newer comment, such as the
    maintainer's reply, ends the wait. A ``**Progress**`` comment does not (#14946).

    Args:
        comments: Issue comment mappings ordered oldest first.
        now: The current time, with a time zone. None means the current time.

    Returns:
        True while the day of the wait is after the day of ``now`` in UTC.

    Examples:
        >>> MAINTAINER = issue_state.MAINTAINER
        >>> wait = [{"author": {"login": MAINTAINER}, "body": "**Waiting until 2026-12-16**"}]
        >>> [waiting(wait, datetime(2026, 12, d, 23, tzinfo=UTC)) for d in (15, 16)]
        [True, False]
    """
    comments = standing(comments)
    day = waiting_day(comments[-1]["body"]) if comments else None
    if day is None:
        return False
    today = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%d")
    return day[:10] > today


def holds(comments: list[dict]) -> bool:
    """Whether an issue waits on an answer (:func:`asked`) or on a day (:func:`waiting`).

    Args:
        comments: Issue comment mappings ordered oldest first.

    Returns:
        True when no agent may take up the issue now.
    """
    return asked(comments) or waiting(comments)


def reply_time(comments: list[dict]) -> str:
    """The time of the newest comment of :func:`standing`, which is the reply.

    The resume of an answered issue claims a branch named with this time (#6725). So each
    reply is resumed by one agent, and a later reply can be resumed again.

    Args:
        comments: The issue's comments, oldest first, with an answer as the newest.

    Returns:
        The time, for example ``20261124T194025Z``.
    """
    return re.sub(r"[-:]", "", standing(comments)[-1]["createdAt"])


def claim_command(issue: dict) -> str:
    """The command that claims ``issue`` (#6725).

    Args:
        issue: A pick or a runner-up. An answered one has ``reply_at``, and one of this
            agent's own has ``own``.

    Returns:
        The ``issue_state.py --claim`` command, with ``--reply`` for an answered issue. An
        issue of this agent's own needs no claim, so it gets a note in place of a command.
    """
    if issue.get("own"):
        return "already yours: no claim needed"
    reply = f" --reply {issue['reply_at']}" if issue.get("reply_at") else ""
    return f"python3 scripts/issue_state.py --claim {issue['number']}{reply}"


def for_muse(issue: dict) -> bool:
    """Whether the issue is Muse's (label ``muse``), which this loop never takes or ranks.

    Args:
        issue: The issue, with its ``labels``.

    Returns:
        True when the issue has the label ``muse``.

    Examples:
        >>> for_muse({"labels": [{"name": "muse"}]}), for_muse({"labels": []})
        (True, False)
    """
    return issue_state.MUSE in labels(issue)


def unstarted(issues: list[dict], states: dict) -> list[dict]:
    """Issues whose Linear state isn't In Progress or In Review, not held back, not Muse's.

    A release issue is left out too: only ``--claim-release`` gives a release to an agent (#9898).

    Args:
        issues: GitHub issue mappings to filter.
        states: Linear state and priority metadata keyed by issue number string.

    Returns:
        Filtered list of unstarted candidate issue mappings.
    """
    return [
        i
        for i in issues
        if states.get(str(i["number"]), {}).get("state") not in STARTED
        and issue_state.PROPOSED not in labels(i)
        and not for_muse(i)
        and not is_release_issue(i)
    ]


def unprioritised(issues: list[dict], states: dict) -> list[dict]:
    """Open issues that neither Linear nor a `priority:` label gives a priority.

    Muse's issues (:func:`for_muse`) and release issues (#9898) are left out.

    Args:
        issues: GitHub issue mappings to filter.
        states: Linear state and priority metadata keyed by issue number string.

    Returns:
        Issue mappings that have no priority set.
    """
    return [
        i
        for i in issues
        if priority(i, states.get(str(i["number"]), {})) == NO_PRIORITY
        and not for_muse(i)
        and not is_release_issue(i)
    ]


def describe(issue: dict) -> str:
    """One line: number, title, area and priority label.

    Args:
        issue: GitHub issue mapping with number, title, and labels.

    Returns:
        Formatted single-line summary string.
    """
    prio = next((n for n in labels(issue) if n.startswith("priority: ")), "no priority")
    return f"#{issue['number']} {issue['title']} ({area(issue)}, {prio})"


def pull_choice(result: dict, args: list[str], own: list[int] | tuple = ()) -> int | None:
    """The number of the issue that ``--pull`` adds (#3612, #6774).

    A number after ``--pull`` must be the pick, a runner-up or an issue in ``own``. A claim
    sets its issue In Progress, so the next run no longer offers it. The claim makes it
    this agent's, and ``--pull`` takes it all the same (#6774). Any other number stops the
    command, so that text from outside can't make an agent pull an unrelated issue.

    Args:
        result: ``choose``'s result, with the pick and the runners-up.
        args: The command's arguments, with ``--pull`` among them.
        own: The issues that this agent claims (``claims.own_claims``).

    Returns:
        The named issue's number. With no number, the pick's number when the pick comes
        from the backlog, else None: the caller then looks in ``own``.
    """
    at = args.index("--pull")
    named = args[at + 1].lstrip("#") if at + 1 < len(args) else ""
    if not named.isdigit():
        return result["pick"]["number"] if result["pulled"] and result["pick"] else None
    offered = {i["number"] for i in (result["pick"], *result["runners_up"]) if i}
    if int(named) not in offered | set(own):
        sys.exit(
            f"#{named} is not the pick, a runner-up or an issue that you claim: pull one of those."
        )
    return int(named)

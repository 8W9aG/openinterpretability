"""Release the experiment claims that their agents abandoned (issue #3243).

An agent claims a unit with a draft PR from ``experiment/<key>``, whose first commit is
``Claim <key>`` (``draw_steps._claim``). The planner gives a claimed unit less weight, so a
claim that its agent abandoned keeps other agents off the unit. A claim is abandoned when:

- the PR is a draft, and every commit in it is a ``Claim`` commit;
- its last commit and its last update are both more than :data:`HOURS` hours old;
- no one has commented on it or reviewed it. This script's own comment doesn't count, so a
  claim that an earlier run failed to release is tried again (#9870).

What happens next depends on what the claim changed:

- **No file:** the PR closes, then a comment. Its branch goes too, unless it is a fork's.
- **Only the draw's ledger entry** (``wiki/ledger/``): the draft closes, and a ready PR from
  the same branch replaces it, then a comment. ``auto-merge.yml`` lands it, since it changes
  only ``wiki/``. The draw stays on record, as the loop's rule for a stopped claim asks. A
  fork's draft is marked ready in place, because this script cannot open a PR from a fork.
  The script does not mark the draft ready. GitHub refuses that call to a fine-grained
  token, and a PR that ``github.token`` marks ready starts no CI.
- **Any other file:** nothing. That is work, not a bare claim.

The daily workflow ``.github/workflows/expire-claims.yml`` runs it::

    python3 scripts/expire_claims.py --dry-run   # print what it would do
    python3 scripts/expire_claims.py             # do it
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta

HOURS = 6  # hours with no commit and no update before a claim is abandoned (#10682)
LEDGER = "wiki/ledger/"  # the draw's ledger entry, which a claim commit adds
# Cheap fields, read for every draft.
LIST = "number,title,headRefName,baseRefName,isDraft,isCrossRepository,updatedAt"
DETAIL = "body,commits,files,reviews,comments"  # per PR: one query for all would be too big
MARKER = "**Expired claim**"  # starts this script's comments, so that a later run knows them
REASON = (
    MARKER + " (scripts/expire_claims.py, #3243). This draft holds only its claim "
    "commit, and it has had no commit, update or comment for {hours} hours, so its agent "
    "stopped. The claim kept other agents off the unit. {action} To study the unit again, "
    "draw it with `open-interpretability next`, which makes a new claim."
)
CLOSE = "It closes now, with its branch."
LAND = "It holds the draw's ledger entry, so {url} replaces it: a ready PR that merges by itself."
LAND_FORK = "It holds the draw's ledger entry, so it is marked ready, and it merges by itself."
REPLACES = "\n\nReplaces #{number}, an expired claim (scripts/expire_claims.py)."


def stale(when: str, now: datetime, hours: int = HOURS) -> bool:
    """Return whether an ISO 8601 time is more than ``hours`` hours before ``now``.

    Args:
        when: The time, as GitHub gives it (``2026-11-24T17:50:54Z``).
        now: The time now.
        hours: The age limit in hours.

    Returns:
        True when the time is older than the limit.

    Examples:
        >>> now = datetime(2026, 12, 1, tzinfo=UTC)
        >>> stale("2026-11-27T23:59:59Z", now), stale("2026-11-28T00:00:01Z", now)
        (True, False)
    """
    return datetime.fromisoformat(when.replace("Z", "+00:00")) < now - timedelta(hours=hours)


def action(pr: dict, now: datetime, hours: int = HOURS) -> str | None:
    """Decide what to do with one open PR.

    Args:
        pr: The PR, with the fields of :data:`LIST` and :data:`DETAIL`, as ``gh`` gives them.
        now: The time now.
        hours: Hours with no commit and no update before a claim is abandoned.

    Returns:
        ``"close"`` for an abandoned claim that changes no file, ``"land"`` for one that
        changes only ledger entries, or None to leave the PR alone.
    """
    commits = pr["commits"]
    if not pr["headRefName"].startswith("experiment/") or not pr["isDraft"] or not commits:
        return None
    if not all(c["messageHeadline"].startswith("Claim ") for c in commits):
        return None
    if pr["reviews"] or any(not c["body"].startswith(MARKER) for c in pr["comments"]):
        return None
    last = max(c["committedDate"] for c in commits)
    if not (stale(last, now, hours) and stale(pr["updatedAt"], now, hours)):
        return None
    paths = [f["path"] for f in pr["files"]]
    if not paths:
        return "close"
    return "land" if all(p.startswith(LEDGER) for p in paths) else None


def gh(*args: str) -> str:  # pragma: no cover - runs gh
    """Run ``gh`` and return its output.

    Args:
        args: The arguments after ``gh``.

    Returns:
        The standard output.
    """
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def act(pr: dict, what: str, hours: int) -> None:
    """Close the PR, or land its ledger entry, then comment on it.

    The comment comes last, so a step that fails leaves no comment that says it happened.

    Args:
        pr: The PR.
        what: ``"close"`` or ``"land"``, from :func:`action`.
        hours: The age limit, for the comment.
    """
    number = str(pr["number"])
    if what == "land" and pr["isCrossRepository"]:
        gh("pr", "ready", number)  # a fork's branch: no PR can be opened from it here
        done = LAND_FORK
    elif what == "land":
        done = LAND.format(url=reopen_ready(pr))
    elif pr["isCrossRepository"]:
        gh("pr", "close", number)  # a fork's branch can't be deleted from here
        done = CLOSE
    else:
        gh("pr", "close", number, "--delete-branch")
        done = CLOSE
    gh("pr", "comment", number, "--body", REASON.format(hours=hours, action=done))


def reopen_ready(pr: dict) -> str:
    """Close the draft and open a ready PR from its branch, which CI and auto-merge see.

    GitHub allows one open PR for a branch, so the draft closes first. If the new PR fails,
    the draft opens again, so that a later run can try it again.

    Args:
        pr: The draft PR, with ``title``, ``body``, ``headRefName`` and ``baseRefName``.

    Returns:
        The new PR's URL.
    """
    number = str(pr["number"])
    gh("pr", "close", number)
    body = (pr["body"] or "") + REPLACES.format(number=number)
    head, base = pr["headRefName"], pr["baseRefName"]
    try:
        made = gh("pr", "create", "--head", head, "--base", base, "--title", pr["title"],
                  "--body", body)  # fmt: skip
    except subprocess.CalledProcessError:
        gh("pr", "reopen", number)
        raise
    return made.strip()


def expire_all(claims: list[tuple[dict, str]], hours: int) -> int:
    """Act on every abandoned claim, and go on when one fails.

    Args:
        claims: Each PR with its action, ``"close"`` or ``"land"``.
        hours: The age limit, for the comments.

    Returns:
        The number of claims that failed. The error of each one is printed.
    """
    failed = 0
    for pr, what in claims:
        try:
            act(pr, what, hours)
        except subprocess.CalledProcessError as exc:
            failed += 1
            print(f"failed #{pr['number']}: {(exc.stderr or '').strip() or exc}")
    return failed


def main() -> None:  # pragma: no cover - the command line
    """Find the abandoned claims, and close or land each one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print, change nothing")
    parser.add_argument("--hours", type=int, default=HOURS, help="age limit in hours")
    args = parser.parse_args()
    prs = json.loads(gh("pr", "list", "--state", "open", "--draft", "--search",
                        "head:experiment/", "--limit", "500", "--json", LIST))  # fmt: skip
    now = datetime.now(UTC)
    claims = []
    for pr in sorted(prs, key=lambda p: p["number"]):
        if not stale(pr["updatedAt"], now, args.hours):
            continue  # a recent update: no need to read its commits
        pr |= json.loads(gh("pr", "view", str(pr["number"]), "--json", DETAIL))
        what = action(pr, now, args.hours)
        if what:
            print(f"{what} #{pr['number']} {pr['headRefName']}")
            claims.append((pr, what))
    if not args.dry_run and expire_all(claims, args.hours):
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()

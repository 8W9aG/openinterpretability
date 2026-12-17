"""Add an issue to the next release for ``scripts/next_issue.py --pull`` (#3612, #6774).

A claim sets its issue In Progress, so a run after the claim picks another issue. So the
issue that ``--pull`` adds does not depend on the new pick. It is the issue named after
``--pull``. With no number, it is the backlog pick, else the one issue that this agent
claims with no milestone.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import issue_state  # noqa: E402
from claims import own_claims  # noqa: E402
from issue_resume import view_issue  # noqa: E402
from next_issue_helpers import pull_choice  # noqa: E402

RELEASE_LABEL_COLOR = "BFD4F2"  # matches the repository's release: <version> labels


def pull_into(milestone: str, issue: dict) -> None:
    """Add ``issue`` to ``milestone`` and give it the release label.

    Creates the ``release: <version>`` label when it is missing (#13331).

    Args:
        milestone: Title of the target release milestone.
        issue: GitHub issue mapping to assign to the milestone.
    """
    version = milestone.lstrip("v")
    label = f"release: {version}"
    subprocess.run(["gh", "label", "create", label, "--repo", issue_state.REPO,
                    "--color", RELEASE_LABEL_COLOR, "--description",
                    f"Planned for release {version}", "--force"],
                   check=True, capture_output=True)  # fmt: skip
    subprocess.run(["gh", "issue", "edit", str(issue["number"]), "--repo", issue_state.REPO,
                    "--milestone", milestone, "--add-label", label],
                   check=True, capture_output=True)  # fmt: skip


def pull_target(result: dict, args: list[str]) -> dict:
    """The issue that ``--pull`` adds, read from GitHub (#6774).

    A claim sets the issue In Progress, so a run after the claim picks another issue. So
    the target does not depend on the new pick. It is the issue named after ``--pull``
    (:func:`pull_choice`). With no number, it is the pick when the pick comes from the
    backlog. Else it is the one open issue that this agent claims with no milestone.

    Args:
        result: ``next_issue.choose``'s result.
        args: The command's arguments, with ``--pull`` among them.

    Returns:
        The issue, as :func:`view_issue` gives it.
    """
    claimed = own_claims()
    number = pull_choice(result, args, claimed)
    if number is not None:
        return view_issue(issue_state.REPO, number)
    free = [view_issue(issue_state.REPO, n) for n in claimed]
    free = [i for i in free if i["state"] == "OPEN" and not i.get("milestone")]
    if len(free) != 1:
        found = ", ".join(f"#{i['number']}" for i in free) or "none"
        sys.exit(
            f"--pull needs the issue's number: your claimed issues with no milestone: {found}."
        )
    return free[0]


def pull(result: dict, args: list[str]) -> None:
    """Add the issue that ``--pull`` names to the next release, or say why not.

    A pull that adds nothing stops with a reason and a non-zero exit, never silently.

    Args:
        result: ``next_issue.choose``'s result.
        args: The command's arguments, with ``--pull`` among them.
    """
    if not result["milestone"]:
        sys.exit("No open milestone to pull into.")
    issue = pull_target(result, args)
    if issue["state"] != "OPEN":
        sys.exit(f"#{issue['number']} is closed: nothing to pull.")
    if issue.get("milestone"):
        print(f"#{issue['number']} is in {issue['milestone']['title']} already.")
        return
    pull_into(result["milestone"], issue)
    print(f"Added #{issue['number']} to {result['milestone']}.")

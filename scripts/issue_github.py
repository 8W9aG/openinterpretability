"""GitHub GraphQL helpers for ``scripts/issue_state.py``."""

from __future__ import annotations

import json
import subprocess

EDITS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      userContentEdits(last: 100) { nodes { editedAt editor { login } } }
      timelineItems(itemTypes: [RENAMED_TITLE_EVENT], last: 100) {
        nodes { ... on RenamedTitleEvent { createdAt actor { login } } }
      }
    }
  }
}
"""

CLOSERS_QUERY = """
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    issue(number: $number) {
      closedByPullRequestsReferences(first: 20) {
        nodes { number merged }
      }
      timelineItems(itemTypes: [CLOSED_EVENT], last: 20) {
        nodes { ... on ClosedEvent { closer { __typename ... on PullRequest { number } } } }
      }
    }
  }
}
"""


def graphql_issue(repo: str, query: str, number: str) -> dict:
    """Run one issue GraphQL query through the GitHub CLI and return the issue object.

    Args:
        repo: Repository slug as ``owner/name``.
        query: GraphQL query selecting ``repository.issue``.
        number: GitHub issue number.

    Returns:
        The ``issue`` mapping from the response, or an empty dict if missing.
    """
    owner, name = repo.split("/")
    args = ["gh", "api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}"]
    args += ["-f", f"name={name}", "-F", f"number={number}"]
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)["data"]["repository"]["issue"] or {}


def issue_edits(repo: str, number: str) -> list[tuple[str, str]]:
    """Return each body or title edit on issue ``number`` as ``(ISO time, login)``, oldest first.

    A thumbs up approves the text that the maintainer read. A deleted account has the login ``""``.

    Args:
        repo: Repository slug as ``owner/name``.
        number: GitHub issue number.

    Returns:
        Sorted list of ``(timestamp, editor_login)`` tuples.
    """
    issue = graphql_issue(repo, EDITS_QUERY, number)
    found = [
        (n["editedAt"], (n.get("editor") or {}).get("login", ""))
        for n in issue["userContentEdits"]["nodes"]
    ]
    found += [
        (n["createdAt"], (n.get("actor") or {}).get("login", ""))
        for n in issue["timelineItems"]["nodes"]
    ]
    return sorted(found)


def closing_prs(repo: str, number: str) -> list[int]:
    """Return the sorted numbers of merged pull requests that closed issue ``number``.

    Reads both ``closedByPullRequestsReferences`` and ``CLOSED_EVENT`` closers, because workflow
    closures can leave ``ClosedEvent.closer`` null while the linked PR remains recorded (#13265).

    Args:
        repo: Repository slug as ``owner/name``.
        number: GitHub issue number.

    Returns:
        Sorted unique pull request numbers.
    """
    issue = graphql_issue(repo, CLOSERS_QUERY, number)
    refs = (issue.get("closedByPullRequestsReferences") or {}).get("nodes") or []
    prs = {int(n["number"]) for n in refs if n and n.get("merged") and n.get("number")}
    events = (issue.get("timelineItems") or {}).get("nodes") or []
    for event in events:
        closer = (event or {}).get("closer") or {}
        if closer.get("__typename") == "PullRequest" and closer.get("number"):
            prs.add(int(closer["number"]))
    return sorted(prs)


def closed_by(state: str, prs: list[int]) -> str | None:
    """Why an issue is done already, or None when it is not (#7458).

    An issue is done when it is closed, or when a merged pull request closes it. The second
    case covers an issue that is open again. The Linear sync reopens a closed issue when a
    claim sets it In Progress. It reopens as the maintainer's account.

    Args:
        state: The issue's state, as GitHub gives it (``open`` or ``closed``).
        prs: The merged pull requests that close the issue, from :func:`closing_prs`.

    Returns:
        The reason, which names the pull requests, or None.
    """
    names = ", ".join(f"#{n}" for n in prs)
    if state.lower() == "closed":
        return f"closed by {names}" if names else "closed"
    if names:
        return f"open, but merged {names} closes it: open a new issue for more work"
    return None

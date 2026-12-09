"""Delete the experiment branches whose PRs merged (issue #10498).

``auto-merge.yml`` turns on GitHub's native auto-merge with the workflow token. A PR that
merges this way keeps its head branch, although the repository setting *Automatically
delete head branches* is on. A branch that stays blocks a later claim with the same name.
An event that the workflow token causes starts no workflow, so a ``pull_request: closed``
job can't delete the branch. This script runs on a schedule instead.

It deletes a branch ``experiment/<key>`` only when all of these are true:

- no PR from the branch is open;
- the newest PR from the branch merged;
- the branch tip is the head commit of that merged PR. A commit pushed after the merge,
  for example by a new claim with the same name, keeps the branch.

It never reads or deletes a branch outside ``experiment/``, so ``evidence/*`` stays.

The workflow ``.github/workflows/delete-merged-branches.yml`` runs it::

    python3 scripts/delete_merged_branches.py --dry-run   # print what it would delete
    python3 scripts/delete_merged_branches.py             # delete
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

PREFIX = "experiment/"  # the only branches that this script reads or deletes
BATCH = 50  # branches in one GraphQL query; each costs about one point of the rate limit
NEWEST = 5  # PRs read per branch, newest first; enough to see an open one after a merge
ORDER = "orderBy: {field: CREATED_AT, direction: DESC}"  # newest PR first


def deletable(tip: str, prs: list[dict]) -> int | None:
    """Decide whether a branch can go.

    Args:
        tip: The commit at the tip of the branch.
        prs: The PRs from the branch, newest first, each with ``number``, ``state`` and
            ``headRefOid``, as GraphQL gives them.

    Returns:
        The number of the merged PR when the branch can be deleted, else None.

    Examples:
        >>> deletable("a1", [{"number": 7, "state": "MERGED", "headRefOid": "a1"}])
        7
        >>> deletable("b2", [{"number": 7, "state": "MERGED", "headRefOid": "a1"}]) is None
        True
    """
    if not prs or any(pr["state"] == "OPEN" for pr in prs):
        return None
    newest = prs[0]
    if newest["state"] != "MERGED" or newest["headRefOid"] != tip:
        return None
    return newest["number"]


def query(owner: str, name: str, branches: list[str]) -> str:
    """Build one GraphQL query that reads the newest PRs of each branch.

    Args:
        owner: The repository owner.
        name: The repository name.
        branches: The full branch names, such as ``experiment/<key>``.

    Returns:
        The query. The PRs of ``branches[i]`` are under the alias ``b<i>``.
    """
    fields = "\n".join(
        f"b{i}: pullRequests(headRefName: {json.dumps(branch)}, first: {NEWEST}, {ORDER}) "
        "{ nodes { number state headRefOid } }"
        for i, branch in enumerate(branches)
    )
    repo = f"repository(owner: {json.dumps(owner)}, name: {json.dumps(name)})"
    return f"{{ {repo} {{\n{fields}\n}} }}"


def gh(*args: str) -> str:  # pragma: no cover - runs gh
    """Run ``gh`` and return its output.

    Args:
        args: The arguments after ``gh``.

    Returns:
        The standard output.
    """
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def branches(repo: str) -> dict[str, str]:  # pragma: no cover - runs gh
    """List the experiment branches with their tip commits.

    Args:
        repo: The repository, ``owner/name``.

    Returns:
        Each full branch name, mapped to its tip commit.
    """
    out = gh("api", "--paginate", f"repos/{repo}/git/matching-refs/heads/{PREFIX}",
             "--jq", ".[] | [.ref, .object.sha] | @tsv")  # fmt: skip
    found = {}
    for line in out.splitlines():
        ref, sha = line.split("\t")
        found[ref.removeprefix("refs/heads/")] = sha
    return found


def merged(repo: str, tips: dict[str, str]) -> list[tuple[str, int]]:  # pragma: no cover
    """Find the branches that can be deleted.

    Args:
        repo: The repository, ``owner/name``.
        tips: Each branch, mapped to its tip commit.

    Returns:
        Each branch that can go, with the number of its merged PR.
    """
    owner, name = repo.split("/")
    names = sorted(tips)
    found = []
    for start in range(0, len(names), BATCH):
        chunk = names[start : start + BATCH]
        data = json.loads(gh("api", "graphql", "-f", f"query={query(owner, name, chunk)}"))
        repository = data["data"]["repository"]
        for i, branch in enumerate(chunk):
            number = deletable(tips[branch], repository[f"b{i}"]["nodes"])
            if number is not None:
                found.append((branch, number))
    return found


def delete_all(repo: str, targets: list[tuple[str, int]]) -> int:
    """Delete each branch, and go on when one fails.

    Args:
        repo: The repository, ``owner/name``.
        targets: Each branch with the number of its merged PR.

    Returns:
        The number of branches that failed. The error of each one is printed.
    """
    failed = 0
    for branch, number in targets:
        try:
            # Git Refs DELETE expects git/refs/heads/... (#4326, #6820).
            gh("api", "-X", "DELETE", f"repos/{repo}/git/refs/heads/{branch}")
            print(f"deleted {branch} (#{number})")
        except subprocess.CalledProcessError as exc:
            failed += 1
            print(f"failed {branch} (#{number}): {(exc.stderr or '').strip() or exc}")
    return failed


def main() -> None:  # pragma: no cover - the command line
    """Find the experiment branches whose PRs merged, and delete them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="print, change nothing")
    args = parser.parse_args()
    repo = (
        os.environ.get("GH_REPO")
        or gh("repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner").strip()
    )
    targets = merged(repo, branches(repo))
    if args.dry_run:
        for branch, number in targets:
            print(f"would delete {branch} (#{number})")
        return
    if delete_all(repo, targets):
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    main()

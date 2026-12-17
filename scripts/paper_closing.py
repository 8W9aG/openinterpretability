"""The issues that the current branch closes, found offline for ``make lint`` (#6469).

CI's paper status check (#5395) asks GitHub for the issues that a pull request closes. It
fails when a paper's status line still names one. ``make lint`` has no pull request and
makes no ``gh`` call. So ``scripts/papers.py check`` reads the same issues from git:

- each changelog fragment ``changelog.d/<N>.<type>.md`` that the branch adds;
- each GitHub closing keyword, such as ``Closes #N``, in the branch's commit messages.

A commit that says ``Part of #N`` takes N out, because N stays open after the merge. On
``main`` both sources are empty, and the check runs as it did before.
"""

from __future__ import annotations

import re
import subprocess

BASE = "origin/main"
# The GitHub closing keywords, each followed by one issue number.
CLOSES = re.compile(r"\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+#(\d+)\b", re.I)
PART_OF = re.compile(r"\bpart of\s+#(\d+)\b", re.I)
FRAGMENT = re.compile(r"^changelog\.d/(\d+)\.[a-z]+\.md$")


def closing_issues(added: str, messages: str) -> set[int]:
    """Read the issues that a branch closes from git's output.

    Args:
        added: The paths that the branch adds, one on each line.
        messages: The commit messages of the branch.

    Returns:
        The issue number of each added fragment and each closing keyword, less each issue
        that a message names with ``Part of``.
    """
    fragments = {int(m.group(1)) for line in added.splitlines() if (m := FRAGMENT.match(line))}
    keywords = {int(n) for n in CLOSES.findall(messages)}
    return (fragments | keywords) - {int(n) for n in PART_OF.findall(messages)}


def _git(*args: str) -> str:
    """Run one git command, and return what it prints.

    Args:
        *args: The arguments after ``git``.

    Returns:
        The standard output.
    """
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def branch_closing(base: str = BASE) -> set[int]:
    """Find the issues that the current branch closes, with git only.

    The fragments count from the merge base with ``base``, so fragments that a release
    removed on ``base`` after the branch started do not count. Uncommitted and untracked
    fragments count too.

    Args:
        base: The branch that the current branch merges into.

    Returns:
        The issue numbers. The set is empty when git fails, for example when ``base`` is
        not in a shallow CI checkout.
    """
    try:
        fork = _git("merge-base", base, "HEAD").strip()
        added = _git("diff", "--name-only", "--diff-filter=A", fork, "--", "changelog.d")
        added += _git(
            "ls-files", "--others", "--exclude-standard", "--full-name", "--", "changelog.d"
        )
        messages = _git("log", "--format=%B", f"{fork}..HEAD")
    except (OSError, subprocess.CalledProcessError):
        return set()
    return closing_issues(added, messages)

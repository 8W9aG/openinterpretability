"""Open, update and close the *Nightly reproduction failed* issue (#3184).

``.github/workflows/reproduce-nightly.yml`` runs this after ``open-interpretability
reproduce`` writes ``reproduce.log``. The log has one line for each record, such as
``FAILED: wiki/experiments/x.json`` or ``REPRODUCED: wiki/experiments/x.json``.

- **The run failed:** open the issue, or comment on the open one. The text has the log's
  ``FAILED`` record lines. It also has the ``REPRODUCED`` lines of the records
  that the issue names, so that a pass on a failing night counts. Mismatch details stay in
  the run's log.
- **The run passed:** if this run reproduced records that the open issue names, comment
  with their ``REPRODUCED`` lines. When each record that the issue names has a
  ``REPRODUCED`` line after its last ``FAILED`` line, close the issue.

The issue's text is the ledger. The script reads the body and the comments in time order,
and only the text that the workflow wrote. Anyone can comment on a public issue, so text
from another author is not data here. An issue that names no record stays open: the job
failed in another way, and no record shows that the cause is gone.

Usage::

    python scripts/nightly_issue.py failed reproduce.log
    python scripts/nightly_issue.py passed reproduce.log
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

# The issue's title comes from the workflow's TITLE variable. Only the workflow names it.
# scripts/issue_state.py reads that line to know the issues that workflows open.
TITLE = "TITLE"
BOT = "github-actions[bot]"  # the REST API's login for the workflow token
LIMIT = 60000  # characters of log lines in one issue text, below GitHub's 65536
RECORD = re.compile(
    r"^(FAILED|REPRODUCED): "
    r"(wiki/(?:experiments|explanations)/(?!.*\.\.)[A-Za-z0-9._/-]+\.json)\s*$",
    re.MULTILINE,
)
FAILED_INTRO = (
    "Mismatches can mean a library upgrade shifted activations. Read the run's log for\n"
    "the mismatch details, or when no failed records appear below."
)


def records(text: str) -> list[tuple[str, str]]:
    """Find the record lines in a text.

    Args:
        text: A reproduction log, or an issue's body or comment.

    Returns:
        The ``(status, path)`` of each ``FAILED`` and ``REPRODUCED`` line, in order.

    Examples:
        >>> records(
        ...     "FAILED: wiki/experiments/a.json\\n"
        ...     "NOT REACHED: wiki/experiments/b.json\\n"
        ...     "REPRODUCED: wiki/explanations/c.json\\n"
        ... )
        [('FAILED', 'wiki/experiments/a.json'), ('REPRODUCED', 'wiki/explanations/c.json')]
    """
    return RECORD.findall(text)


def ledger(texts: list[str]) -> dict[str, str]:
    """Find the last status of each record that failed in the texts.

    A record is in the result only when it failed once. A later ``REPRODUCED`` line changes
    its status, and a later ``FAILED`` line changes it back.

    Args:
        texts: The issue's body and comments, oldest first.

    Returns:
        ``FAILED`` or ``REPRODUCED`` for each record that the texts name as failed.
    """
    status: dict[str, str] = {}
    for text in texts:
        for result, path in records(text):
            if result == "FAILED" or path in status:
                status[path] = result
    return status


def resolved(status: dict[str, str]) -> bool:
    """Tell whether the cause of the issue is gone.

    Args:
        status: The issue's :func:`ledger`.

    Returns:
        True when the issue names records, and each one reproduced after it last failed.
    """
    return bool(status) and all(result == "REPRODUCED" for result in status.values())


def named_passes(log: str, status: dict[str, str]) -> list[str]:
    """Find the passes in a log of the records that the issue names.

    Args:
        log: The run's reproduction log.
        status: The issue's :func:`ledger`.

    Returns:
        The log's ``REPRODUCED`` lines for the records in ``status``.
    """
    found = records(log)
    return [f"REPRODUCED: {p}" for result, p in found if result == "REPRODUCED" and p in status]


def failure_text(log: str, run_url: str, passes: list[str]) -> str:
    """Write the issue's text for a failed run.

    Args:
        log: The run's reproduction log.
        run_url: The run's page.
        passes: The ``REPRODUCED`` lines of the records that the issue names.

    Returns:
        The text, with the log's ``FAILED`` record lines and then ``passes``.
    """
    failures = "\n".join(f"FAILED: {p}" for result, p in records(log) if result == "FAILED")
    text = f"Run: {run_url}\n\n{FAILED_INTRO}\n\n```text\n{failures[:LIMIT]}\n```\n"
    if passes:
        text += "\nThese records that this issue names reproduced:\n\n```text\n"
        text += "\n".join(passes) + "\n```\n"
    return text


def pass_text(run_url: str, passes: list[str], closing: bool) -> str:
    """Write the comment for a passed run that reproduced records that the issue names.

    Args:
        run_url: The run's page.
        passes: The ``REPRODUCED`` lines of the records that the issue names.
        closing: True when the comment closes the issue.

    Returns:
        The comment's text.
    """
    text = f"Run: {run_url}\n\nThese records that this issue names reproduced:\n\n```text\n"
    text += "\n".join(passes) + "\n```\n"
    if closing:
        text += (
            "\nEach record that this issue names reproduced after it last failed, so the "
            "cause is gone. Closed by `scripts/nightly_issue.py` (#3184).\n"
        )
    return text


def title() -> str:
    """Read the issue's title from the workflow.

    Returns:
        The value of the ``TITLE`` environment variable.

    Raises:
        SystemExit: When the variable is not set.
    """
    if not os.environ.get(TITLE):
        raise SystemExit(f"Set {TITLE} to the issue's title, as reproduce-nightly.yml does.")
    return os.environ[TITLE]


def _gh(*args: str) -> str:
    """Run ``gh`` and return its output.

    Args:
        args: The arguments after ``gh``.

    Returns:
        The standard output.
    """
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def open_issue() -> int | None:
    """Find the open issue that this workflow opened.

    Returns:
        Its number, or None when no such issue is open.
    """
    # Only an issue that the workflow opened, with the exact title.
    want = json.dumps(title())
    out = _gh(
        "issue", "list", "--state", "open", "--author", "app/github-actions",
        "--search", f'"{title()}" in:title', "--json", "number,title",
        "--jq", f"map(select(.title == {want})) | .[0].number // empty",
    )  # fmt: skip
    return int(out) if out.strip() else None


def issue_texts(number: int) -> list[str]:
    """Read the issue's body and comments that the workflow wrote.

    Args:
        number: The issue.

    Returns:
        The texts, oldest first.
    """
    pick = f'select(.user.login == "{BOT}") | .body // "" | @json'
    body = _gh("api", f"repos/{{owner}}/{{repo}}/issues/{number}", "--jq", pick)
    comments = _gh(
        "api", "--paginate", f"repos/{{owner}}/{{repo}}/issues/{number}/comments",
        "--jq", f".[] | {pick}",
    )  # fmt: skip
    return [json.loads(line) for line in (body + comments).splitlines() if line.strip()]


def _post(number: int | None, text: str) -> None:
    """Open the issue with a text, or comment on it.

    Args:
        number: The open issue, or None to open one.
        text: The body or the comment.
    """
    path = Path("nightly-issue.md")
    path.write_text(text, encoding="utf-8")
    if number is None:
        _gh("issue", "create", "--title", title(), "--body-file", str(path))
    else:
        _gh("issue", "comment", str(number), "--body-file", str(path))


def failed(log: str, run_url: str) -> None:
    """Open the issue for a failed run, or comment on the open one.

    Args:
        log: The run's reproduction log.
        run_url: The run's page.
    """
    number = open_issue()
    status = ledger(issue_texts(number)) if number is not None else {}
    _post(number, failure_text(log, run_url, named_passes(log, status)))


def passed(log: str, run_url: str) -> str:
    """Comment on the open issue with the named records that reproduced, and maybe close it.

    Args:
        log: The run's reproduction log.
        run_url: The run's page.

    Returns:
        What it did, for the job's log.
    """
    number = open_issue()
    if number is None:
        return "No open issue."
    texts = issue_texts(number)
    passes = named_passes(log, ledger(texts))
    if not passes:
        return f"#{number}: this run reproduced none of the records that it names."
    closing = resolved(ledger([*texts, "\n".join(passes)]))
    _post(number, pass_text(run_url, passes, closing))
    if not closing:
        return f"#{number}: {len(passes)} named record(s) reproduced; others are left."
    _gh("issue", "close", str(number))
    return f"#{number}: closed, each named record reproduced."


def main(argv: list[str] | None = None) -> None:
    """Read the arguments, then act on the issue for a failed or a passed run.

    Args:
        argv: The command-line arguments, or None for ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("outcome", choices=["failed", "passed"])
    parser.add_argument("log", type=Path, help="reproduce.log")
    args = parser.parse_args(argv)
    # The runner sets these GITHUB_ variables in every job.
    run_url = "{}/{}/actions/runs/{}".format(
        os.environ.get("GITHUB_SERVER_URL", "https://github.com"),
        os.environ.get("GITHUB_REPOSITORY", ""),
        os.environ.get("GITHUB_RUN_ID", ""),
    )
    log = args.log.read_text(encoding="utf-8") if args.log.exists() else ""
    if args.outcome == "failed":
        failed(log, run_url)
    else:
        print(passed(log, run_url))


if __name__ == "__main__":
    main()

"""``explain --record``: land the explanation record as its own PR (#4475).

The record is landed as an experiment is, with the experiment loop's code
(:mod:`openinterpretability.loops.experiment_loop`). In the current checkout, on a branch from a
fresh ``origin/main``, it goes on its own branch. The checkout returns to where it was.
``open-interpretability check`` passes, and a ready PR is opened.
:func:`~openinterpretability.loops.experiment_loop.land` waits for the checks and merges it when the
merge rules allow. They allow a PR that changes only ``wiki/``.

A second explanation of the same prompt and model adds a newer file under the same prompt
id. The site shows the newest record of each prompt, so its page is updated, not doubled.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from openinterpretability.checking.signing import sign_written, signature_path
from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.records.explanation_records import ExplanationRecord, record_path


def branch_name(record: ExplanationRecord, now: datetime | None = None) -> str:
    """``explanation/<model slug>-<prompt id>-<UTC time>``: one branch per landing.

    Args:
        record: Explanation record to land.
        now: Timestamp for the branch name. Uses the current UTC time when ``None``.

    Returns:
        Branch name ``explanation/<model slug>-<prompt id>-<UTC timestamp>``.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(model_name="demo/m", prompt_id="abc123")
        >>> branch_name(rec, datetime(2026, 1, 1, tzinfo=UTC))
        'explanation/demo--m-abc123-20260101T000000Z'
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"explanation/{model_slug(record.model_name)}-{record.prompt_id}-{stamp}"


def pr_body(record: ExplanationRecord) -> str:
    """What the PR says: the shares, the coverage and the experiments the run landed.

    Args:
        record: Explanation record to summarize.

    Returns:
        Markdown pull request body summarizing the explanation record.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(model_name="m", answer="!", prompt="Hi",
        ...     explained_share=0.5, prompt_coverage=None, run=None)
        >>> pr_body(rec).splitlines()[0]
        "An explanation of m's answer '!' to:"
    """
    lines = [
        f"An explanation of {record.model_name}'s answer {record.answer!r} to:",
        "",
        f"> {record.prompt}",
        "",
        f"- **Explained share:** {record.explained_share:.1%} of the answer's attribution "
        f"is in VERIFIED units, or in units of VERIFIED superpositions and circuits.",
    ]
    if record.prompt_coverage is not None:
        random = "—" if record.random_coverage is None else f"{record.random_coverage:.1%}"
        lines.append(f"- **Prompt coverage:** {record.prompt_coverage:.1%}, against "
                     f"{random} for random units of the same count.")  # fmt: skip
    if record.run is not None:
        run = record.run
        lines.append(f"- **The run:** from {run.share_before:.1%} to {run.share_after:.1%}. "
                     f"It stopped because {run.stopped}.")  # fmt: skip
        lines += [f"  - landed: {landed}" for landed in run.landed]
        lines += [f"  - left open: {url}" for url in run.left_open]
        lines += [f"  - pending, counted before it merges: {p}" for p in run.pending]
        lines += [f"  - shared from a local run: {x}" for x in run.local]
    lines += ["", "Written by `open-interpretability explain --record` (#4475)."]
    return "\n".join(lines)


def land_record(record: ExplanationRecord) -> tuple[str, bool]:
    """Land ``record`` as its own PR.

    Return the PR's URL, and whether it merged.

    Args:
        record: Explanation record to write, commit, and land.

    Returns:
        Pair of ``(pr_url, merged)`` for the opened pull request.

    Raises:
        LoopError: If tracked files in the checkout are changed, or the fetch fails.
    """
    from openinterpretability.loops.experiment_loop import (
        LoopError,
        sh,
    )
    from openinterpretability.loops.git_fetch import fetch_main_or_raise

    # Land from the current checkout, with no worktree (#4518). Tracked changes would
    # go onto the branch, so a dirty tree stops here. The record's own file is untracked.
    if sh(["git", "status", "--porcelain", "--untracked-files=no"]):
        raise LoopError("the checkout has uncommitted changes: commit or stash them first")
    start = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    detached = ["--detach"] if start == "HEAD" else []  # no branch name to return to
    if detached:
        start = sh(["git", "rev-parse", "HEAD"])
    fetch_main_or_raise(LoopError, "`git fetch origin` failed")
    branch = branch_name(record)
    sh(["git", "switch", "--quiet", "-c", branch, "origin/main"])
    try:
        return _land_on_branch(record, branch)
    finally:
        sh(["git", "switch", "--quiet", *detached, start])


def _land_on_branch(record: ExplanationRecord, branch: str) -> tuple[str, bool]:
    """Write, check, commit, push and open the PR for ``record`` on the checked-out ``branch``.

    Args:
        record: Explanation record to write and land.
        branch: Branch that is checked out.

    Returns:
        Pair of ``(pr_url, merged)`` for the opened pull request.
    """
    from openinterpretability.loops.experiment_loop import (
        land,
        openinterpretability,
        pr_url,
        say,
        sh,
    )

    path = record_path(DEFAULT_WIKI_DIR, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((record.model_dump_json(indent=1) + "\n").encode())
    # Sign and check before the commit, so a record that CI would refuse never leaves this machine.
    signed = sign_written(path)
    openinterpretability(["check", "--base-ref", "origin/main"])
    title = f"Explanation: {record.model_name} · {record.prompt_id}"
    sh(["git", "add", str(path), *([str(signature_path(path))] if signed else [])])
    sh(["git", "commit", "--quiet", "-m", title])
    sh(["git", "push", "--quiet", "-u", "origin", branch])
    sh(["gh", "pr", "create", "--title", title, "--body", pr_body(record)])
    url = pr_url()
    say(f"explanation PR: {url}")
    return url, land(url)


def write_local(record: ExplanationRecord, wiki_dir: Path) -> Path:
    """Write ``record`` under ``wiki_dir``, with no PR (``--no-land``).

    Args:
        record: Explanation record to write.
        wiki_dir: Root wiki directory where the record file goes.

    Returns:
        Path to the written JSON record file.

    Examples:
        >>> r = ExplanationRecord(model_name="m", prompt="Hi", position=0, answer="!",
        ...     explained_share=0.5, blocked_share=0.0, prompt_coverage=0.8,
        ...     random_coverage=0.1, units=[], package_version="0.1",
        ...     written=datetime(2026, 1, 1, tzinfo=UTC))
        >>> write_local(r, getfixture("tmp_path")).name
        '20260101T000000Z.json'
    """
    path = record_path(Path(wiki_dir), record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((record.model_dump_json(indent=1) + "\n").encode())
    sign_written(path)
    return path

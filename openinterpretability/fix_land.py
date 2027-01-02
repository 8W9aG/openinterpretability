"""``fix record --land``: land a fix record and its patch as their own PR (#13500).

It works as ``explain --record`` does (:mod:`openinterpretability.explain.running.explain_land`). In
the loop's worktree, at a fresh ``origin/main``, :func:`write_fix` seals the plan's chosen patch
and writes the draft fix record. Both go on their own branch. ``open-interpretability
check`` passes. ``evidence push`` puts the patch's tensors on ``evidence/<branch>``, and the
deploy uploads them to the evidence dataset after the merge (#13495). Then a ready PR is
opened, and :func:`~openinterpretability.loops.experiment_loop.land` hands it to the merge rules.
"""

from __future__ import annotations

import os
from pathlib import Path

from openinterpretability.core.analysis.patch_units import PATCH_UNITS_WIKI
from openinterpretability.core.identifiers import model_slug
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.records.fix_records import FIXES_WIKI, FixRecord


def branch_name(record: FixRecord) -> str:
    """``fix/<model slug>-<fix id>-<UTC stamp>``: one branch for each version of a fix.

    Args:
        record: Fix record to land.

    Returns:
        The branch's name.

    Examples:
        >>> from types import SimpleNamespace
        >>> rec = SimpleNamespace(problem=SimpleNamespace(model_name="o/m"), id="abc",
        ...                       stamp="20260101T000000Z")
        >>> branch_name(rec)
        'fix/o--m-abc-20260101T000000Z'
    """
    return f"fix/{model_slug(record.problem.model_name)}-{record.id}-{record.stamp}"


def pr_body(record: FixRecord) -> str:
    """What the PR says: the problem, the chosen setting and its measures, and the status.

    Args:
        record: Fix record to summarize.

    Returns:
        Markdown pull request body.

    Examples:
        >>> from types import SimpleNamespace
        >>> point = SimpleNamespace(name="a", generality=0.9, interference=0.01)
        >>> rec = SimpleNamespace(
        ...     problem=SimpleNamespace(model_name="m", family="f.jsonl"),
        ...     plan=SimpleNamespace(points=[point], floor=0.8, knee="a"),
        ...     chosen=SimpleNamespace(setting="a", patch_id="p" * 64), status="draft")
        >>> pr_body(rec).splitlines()[0]
        'A fix of m for the family in `f.jsonl`.'
    """
    lines = [f"A fix of {record.problem.model_name} for the family in `{record.problem.family}`.",
             ""]  # fmt: skip
    chosen = record.chosen
    if chosen is None:
        lines.append(
            f"- **Chosen:** none. No setting reached the floor of {record.plan.floor:.0%}."
        )
    else:
        point = next(p for p in record.plan.points if p.name == chosen.setting)
        lines += [
            f"- **Chosen:** `{chosen.setting}`. Generality {point.generality:.1%} (floor "
            f"{record.plan.floor:.0%}). Interference {point.interference:.4f}.",
            f"- **Knee:** `{record.plan.knee}`.",
        ]
        if chosen.patch_id:
            lines.append(f"- **Patch:** `{chosen.patch_id[:12]}`. Its tensors are on this "
                         "branch's evidence branch, and the deploy publishes them.")  # fmt: skip
    lines += [f"- **Status:** `{record.status}`.", "",
              "Written by `open-interpretability fix record --land` (#13500)."]  # fmt: skip
    return "\n".join(lines)


def family_in(family: Path, repo: Path, worktree: Path) -> Path:
    """The family file's path in ``worktree``, the same file that the plan read.

    The record keeps the family's path and hash. So the path must be inside the repository,
    and the file at ``origin/main`` must be the same as the one that the plan used.

    Args:
        family: The family file, as given.
        repo: The main repository.
        worktree: The loop's worktree, at ``origin/main``.

    Returns:
        The family's path relative to the repository root.

    Raises:
        ValueError: The family is outside the repository, or ``origin/main`` has another
            version of it.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     repo, loop = Path(d, "repo"), Path(d, "loop")
        ...     for folder in (repo, loop):
        ...         _ = folder.mkdir()
        ...         _ = (folder / "f.jsonl").write_text("a")
        ...     str(family_in(repo / "f.jsonl", repo, loop))
        'f.jsonl'
    """
    source = family.resolve()
    try:
        relative = source.relative_to(repo.resolve())
    except ValueError:
        raise ValueError(f"{family} is outside the repository; commit the family first") from None
    target = worktree / relative
    if not target.is_file() or target.read_bytes() != source.read_bytes():
        raise ValueError(f"origin/main has another version of {relative}; merge it first")
    return relative


def land_fix(plan_dir: Path, family: Path, model_name: str) -> tuple[str, bool]:
    """Write the plan's fix record and patch, and land them as their own PR.

    Args:
        plan_dir: The plan's folder, with ``summary.json``.
        family: The family file that the plan used.
        model_name: The base model.

    Returns:
        Pair of ``(pr_url, merged)``.
    """
    from openinterpretability.cli.runs.cli_loop import loop_worktree
    from openinterpretability.fix.record import write_fix
    from openinterpretability.loops.experiment_loop import (
        land,
        openinterpretability,
        pr_url,
        reset,
        say,
        sh,
    )
    from openinterpretability.patches.store import patches_dir

    repo, worktree = loop_worktree()
    plan_dir = plan_dir.resolve()  # before the chdir
    os.chdir(worktree)
    reset()
    relative = family_in(family, repo, worktree)
    wiki = Path(DEFAULT_WIKI_DIR)
    path = write_fix(plan_dir, relative, model_name, wiki)
    record = FixRecord.model_validate_json(path.read_bytes())
    branch = branch_name(record)
    title = f"Fix: {model_name} · {record.id}"
    sh(["git", "switch", "--quiet", "-c", branch])  # the new files come with it
    sh(["git", "add", str(wiki / FIXES_WIKI), str(patches_dir(wiki))])
    if (units := wiki / PATCH_UNITS_WIKI).exists():  # the units that the patch changes (#15079)
        sh(["git", "add", str(units)])
    # "GIT" also runs on a case-insensitive file system (macOS), so mutmut's upper-case
    # mutant of this line survives there.
    sh(["git", "commit", "--quiet", "-m", title])  # pragma: no mutate, equivalent: see above
    openinterpretability(["check", "--base-ref", "origin/main"])
    openinterpretability(["evidence", "push"])  # the patch's tensors (#13495)
    sh(["git", "push", "--quiet", "-u", "origin", branch])  # pragma: no mutate, as the commit
    sh(["gh", "pr", "create", "--title", title, "--body", pr_body(record)])  # pragma: no mutate
    url = pr_url()
    say(f"fix PR: {url}")
    return url, land(url)

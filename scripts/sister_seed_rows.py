"""Record the rotation seed in the sister rows measured before #3699 (#9040).

Issue #3699 changed the string that seeds each sister rotation (``harness/sisters.py``). A
measured ``rotated`` value written before that change reproduces only with the old seed
(``docs/analyses/sister-rotation-seed.md``). This script finds those rows and sets their
``rotation_seed`` to ``legacy``.

A row is dated by its first-parent history on ``main``. It is the first commit in which the
row's slug, other model and ``rotated`` value all appear. The row is legacy when #3699's
commit is not an ancestor of that commit::

    uv run python scripts/sister_seed_rows.py
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import click

from openinterpretability.crossmodel.sisters import SisterRow

ROWS = Path("docs/analyses/sister-neurons.jsonl")
SEED_CHANGE = "ad5ee49f152f92da58a75816283ba0064f1528f8"  # #3699, merged 2026-11-14


def key(row: dict) -> tuple[str, str, float] | None:
    """The identity of a measured value: slug, other model and ``rotated``.

    Args:
        row: One sister row, as a dict.

    Returns:
        The key, or None for a row with no measured ``rotated`` value.
    """
    if row.get("rotated") is None:
        return None
    return row["slug"], row["other"], row["rotated"]


def first_seen(history: Iterable[tuple[bool, list[dict]]]) -> dict[tuple, bool]:
    """For each measured value, whether it first appeared after the seed changed.

    Args:
        history: The file's versions, oldest first. Each is ``(after, rows)``. ``after`` is
            True when the version's commit contains the seed change.

    Returns:
        ``{key: after}`` for the first version that holds each key.
    """
    out: dict[tuple, bool] = {}
    for after, rows in history:
        for row in rows:
            if (k := key(row)) is not None:
                out.setdefault(k, after)
    return out


def mark(rows: list[SisterRow], first: dict[tuple, bool]) -> Counter:
    """Set ``rotation_seed`` to ``legacy`` on each measured row first seen before the change.

    Args:
        rows: The current rows. They are changed in place.
        first: The result of :func:`first_seen`.

    Returns:
        The number of legacy rows by ``(source model slug, other model)``.

    Raises:
        KeyError: If a measured row is in no version of the history.
    """
    counts: Counter = Counter()
    for i, row in enumerate(rows):
        k = key(row.model_dump())
        if k is None or first[k]:
            continue
        rows[i] = row.model_copy(update={"rotation_seed": "legacy"})
        counts[(row.slug.split("/")[0], row.other)] += 1
    return counts


def git(*args: str) -> str:
    """Run git and return its output.

    Args:
        *args: The git arguments.

    Returns:
        The standard output.
    """
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def history(path: Path, ref: str) -> Iterable[tuple[bool, list[dict]]]:
    """Yield each first-parent version of ``path`` on ``ref``, oldest first.

    Args:
        path: The rows file, relative to the repository root.
        ref: The branch whose history is read.

    Yields:
        ``(after, rows)``, where ``after`` says if the commit contains the seed change.
    """
    log = git("log", "--reverse", "--first-parent", "--format=%H", ref, "--", str(path))
    for commit in log.split():
        after = subprocess.run(
            ["git", "merge-base", "--is-ancestor", SEED_CHANGE, commit], check=False
        ).returncode == 0  # fmt: skip
        text = git("show", f"{commit}:{path}")
        yield after, [json.loads(line) for line in text.splitlines()]


@click.command()
@click.option("--rows", "rows_path", type=click.Path(exists=True, path_type=Path), default=ROWS,
              show_default=True)  # fmt: skip
@click.option("--ref", default="origin/main", show_default=True, help="The history to read.")
def main(rows_path: Path, ref: str) -> None:
    """Mark the legacy rows of ``rows_path`` and print the count by pair.

    Args:
        rows_path: The sister rows.
        ref: The branch whose history dates the rows.
    """
    first = first_seen(history(rows_path, ref))
    rows = [SisterRow.model_validate_json(line) for line in rows_path.open()]
    counts = mark(rows, first)
    rows_path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    for (source, other), n in sorted(counts.items()):
        click.echo(f"{source} -> {other}: {n}")
    click.echo(f"{sum(counts.values())} legacy rows")


if __name__ == "__main__":
    main()

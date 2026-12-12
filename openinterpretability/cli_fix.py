"""``open-interpretability fix``: plan a fix across many techniques (#13180, #5220).

``fix frontier`` reads the rows of a fix plan, one row for each fit. It finds the
generality–interference frontier and its knee (``openinterpretability/fix/frontier.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.fix.frontier import choose, read_rows


@cli.group(name="fix")
def fix_group() -> None:
    """Plan a fix of a failure family across many techniques."""


@fix_group.command(name="frontier")
@click.argument("plan", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out", type=click.Path(dir_okay=False, path_type=Path),
              help="Write the summary JSON to this file.")  # fmt: skip
def frontier_command(plan: Path, out: Path | None) -> None:
    """Print each setting of PLAN, with its frontier and knee marks.

    PLAN is a JSONL file. Each row is one fit, with ``setting``, ``generality``,
    ``interference`` and, for a control, ``control: true``.

    Args:
        plan: The plan file.
        out: Where the summary JSON goes, if given.

    Raises:
        click.ClickException: PLAN has no row with a setting.
    """
    rows = read_rows(plan)
    if not rows:
        raise click.ClickException(f"{plan} has no row with a setting")
    summary = choose(rows)
    front = set(summary["frontier"])
    by_generality = sorted(summary["points"], key=lambda p: -p["generality"])
    for p in by_generality:
        mark = ("KNEE" if p["name"] == summary["knee"] else "frontier" if p["name"] in front
                else "control" if p["control"] else "")  # fmt: skip
        click.echo(f"{p['name']:<28} generality {p['generality']:.3f}  "
                   f"interference {p['interference']:.4f}  {mark}".rstrip())  # fmt: skip
    click.echo(f"knee: {summary['knee']}")
    if out:
        out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

"""``open-interpretability fix promote``: a fix record's ``fixed`` version (#13532)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import wiki_dir_option
from openinterpretability.cli.runs.cli_fix import fix_group


@fix_group.command(name="promote")
@click.argument("record", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--report", required=True,
              type=click.Path(exists=True, dir_okay=False, path_type=Path),
              help="The interference report (JSONL) that the decision used.")  # fmt: skip
@click.option("--decision", "decisions", multiple=True,
              help="A link to a maintainer's decision that the fix meets #5220 §9.1.")  # fmt: skip
@click.option("--stopped", multiple=True,
              help="A footprint unit's slug that counts as stopped (no keep test).")  # fmt: skip
@wiki_dir_option()
def promote_command(record: Path, report: Path, decisions: tuple[str, ...],
                    stopped: tuple[str, ...], wiki_dir: Path) -> None:  # fmt: skip
    """Write the ``fixed`` version of the fix RECORD (#13532).

    The maintainer decides that the fix meets #5220 §9.1. This writes the decision down:
    status ``fixed``, REPORT's summary as the chosen fix's interference, the decision
    links and the stopped footprint units. It refuses a record with no sealed patch, a
    train prompt with no explanation record, or a train prompt that the patch gets wrong.

    Args:
        record: The fix record's file.
        report: The interference report.
        decisions: The decision links.
        stopped: The footprint units that count as stopped.
        wiki_dir: The registry to write to.

    Raises:
        click.ClickException: The record fails a check, or REPORT has no summary row.
    """
    from openinterpretability.fix.promote import promote

    try:  # a ValidationError, for a bad link or slug, is a ValueError too
        path = promote(record, report, list(decisions), list(stopped), wiki_dir)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"fix record: {path}")

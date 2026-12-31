"""``open-interpretability loop-tokens``: tokens per loop session and per outcome (#8393)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.loops.loop_tokens import read_session, session_files, summary


@cli.command(name="loop-tokens")
@click.argument("paths", nargs=-1, type=click.Path(exists=True, path_type=Path))
@click.option("--quiet", "-q", is_flag=True, help="Print the totals only.")
def _loop_tokens(paths, quiet):
    """Print each loop session's tokens, then tokens per landed experiment and merged issue.

    PATHS are session results (``logs/loop/<stamp>-<i>.json``) or folders of them;
    ``logs/loop`` by default. scripts/experiment-loop.sh prints this after each session.

    \\f
    Args:
        paths: Files and folders.
        quiet: Print the totals only.
    """
    files = session_files(list(paths) or [Path("logs/loop")])
    sessions = [s for s in map(read_session, files) if s is not None]
    if not quiet:
        for s in sessions:
            click.echo(s.line())
    if len(sessions) != 1 or quiet:  # one session's line already says it all
        for line in summary(sessions):
            click.echo(line)

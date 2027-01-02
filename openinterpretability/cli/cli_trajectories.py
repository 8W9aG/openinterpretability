"""``open-interpretability trajectories``: friction in Claude Code sessions (#3258)."""

from __future__ import annotations

import json
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.core.paths import DEFAULT_WIKI_DIR


@cli.command(name="trajectories")
@click.argument("paths", nargs=-1, required=True, type=click.Path(exists=True, path_type=Path))
@click.option("--top", default=10, show_default=True, help="The most rows of each table.")
@click.option("--json", "as_json", is_flag=True, help="Print the aggregates as JSON only.")
@click.option("--quiet", "-q", is_flag=True, help="Don't print one line per transcript.")
@click.option(
    "--wiki", "wiki_dir", default=DEFAULT_WIKI_DIR, show_default=True,
    type=click.Path(path_type=Path), help="The wiki, whose records the sessions join to.",
)  # fmt: skip
def _trajectories(paths, top, as_json, quiet, wiki_dir):
    """Find friction in Claude Code sessions: failed calls, retries, reads and costs.

    PATHS are Claude Code transcripts (~/.claude/projects/<project>/<session>.jsonl and
    <session>/subagents/agent-<id>.jsonl) or folders of them. The command reads them on
    this machine only. It prints redacted text, with no home directory, no working
    directory and no tokens or keys. --json prints only the aggregates, which you can
    commit to docs/analyses/. Never commit a raw transcript.

    Each experiment session joins to its draw kind, and to the record that it wrote in the
    experiments folder of the wiki. Its subagents join to it. The command also lists the
    strays from a skill. A stray is a skipped step of the draw, a full read of ev.json, or
    a second read of a skill file.

    \\f
    Args:
        paths: Transcripts and folders.
        top: The most rows of each table.
        as_json: Print the aggregates as JSON.
        quiet: Don't print one line per transcript.
        wiki_dir: The wiki folder.
    """
    from openinterpretability.sessions.trajectories import (
        mine,
        report,
        trajectory,
        transcript_files,
    )
    from openinterpretability.sessions.trajectory_joins import join, join_report, mine_joins

    home = str(Path.home())
    found = [trajectory(path, home) for path in transcript_files(list(paths))]
    # The joined tables read the draw kind and record that join() sets on each session.
    join(found, wiki_dir)
    mined = mine(found, top) | mine_joins(found, top)
    if as_json:
        click.echo(json.dumps(mined, indent=2))
        return
    if not quiet:
        for t in found:
            click.echo(t.line())
        click.echo("")
    for line in report(mined) + join_report(mined):
        click.echo(line)

"""``open-interpretability priorities``: list, prune and unlock the priority list (#8491).

:mod:`openinterpretability.priorities` holds the list's format and rules.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import click

from openinterpretability.cli import cli, wiki_dir_option
from openinterpretability.priorities import PRIORITIES_DIR, load, prune


@cli.group(name="priorities")
def priorities_group():
    """The units that `next` draws before any random draw (priorities/).

    \f
    >>> from click.testing import CliRunner
    >>> "prune" in CliRunner().invoke(priorities_group, ["--help"]).output
    True
    """


def _root(wiki_dir: Path) -> Path:
    """The priority list's folder, next to ``wiki_dir``.

    Args:
        wiki_dir: The registry.

    Returns:
        ``<parent of wiki_dir>/priorities``.
    """
    return Path(wiki_dir).parent / PRIORITIES_DIR


@priorities_group.command(name="list")
@wiki_dir_option()
def list_command(wiki_dir):
    """Print each unit by rank: the rank, the unit and the gain that the plan expects.

    \f
    Args:
        wiki_dir: The registry; the list is next to it.

    >>> from click.testing import CliRunner
    >>> CliRunner().invoke(list_command, ["--wiki-dir", "no-such-dir/wiki"]).output
    ''
    """
    for unit in load(_root(wiki_dir)):
        gain = "" if unit.gain is None else f"  ({unit.gain:+.3f})"
        click.echo(f"{unit.rank:6d}  {unit.slug}{gain}")


@priorities_group.command(name="prune")
@wiki_dir_option()
def prune_command(wiki_dir):
    """Delete the file of each unit that is VERIFIED or stopped, and stage the deletion.

    Run it before the commit of a result, so that the pull request that finishes a unit
    also removes it from the list.

    \f
    Args:
        wiki_dir: The registry that says which units are finished; the list is next to it.

    >>> from click.testing import CliRunner
    >>> CliRunner().invoke(prune_command, ["--wiki-dir", "no-such-dir/wiki"]).output
    ''
    """
    for path, why in prune(_root(wiki_dir), wiki_dir):
        # Stage the deletion: `git add wiki` doesn't see this folder, and `git add` fails on
        # a path that no longer exists. Outside a git work tree, the deletion stays unstaged.
        subprocess.run(["git", "rm", "-q", "--cached", "--ignore-unmatch", "--", str(path)],
                       capture_output=True, check=False)  # fmt: skip
        click.echo(f"removed {path} ({why})")


@priorities_group.command(name="unlock")
@click.argument("key")
def unlock_command(key):
    """Remove the lock that a draw took on the unit KEY, once the unit's claim is pushed.

    The draw's claim step runs it (#8703). It does nothing when the lock is gone.

    \f
    Args:
        key: The unit's claim key, such as EleutherAI--pythia-70m-L4-H7.

    >>> from click.testing import CliRunner
    >>> "KEY" in CliRunner().invoke(unlock_command, ["--help"]).output
    True
    """
    from openinterpretability.planner_claims import release_lock

    release_lock(key)

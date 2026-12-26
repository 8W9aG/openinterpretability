"""``open-interpretability claude-session``: one headless Claude Code session (#5831)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.claude_sessions import DRIVER, MAX_TURNS, TOOLS, Session
from openinterpretability.cli import cli


@cli.command(name="claude-session")
@click.option(
    "--driver", default=DRIVER, show_default=True, help="The session's model; '' for claude's own."
)
@click.option("--max-turns", default=MAX_TURNS, show_default=True, type=int, help="0 for no limit.")
@click.option("--provider", default="", help="A provider profile whose environment it runs in.")
@click.option(
    "--tools",
    type=click.Choice(sorted(TOOLS)),
    default="experiment",
    show_default=True,
    help="The tools it may use: an experiment's, or an issue's (#8393).",
)
@click.option(
    "--harness",
    type=click.Choice(["claude", "agy", "codex", "dsh"]),
    default="claude",
    show_default=True,
    help="The CLI that runs the session: Claude Code, Google's Antigravity (agy, #8430) "
    "DeepSeek (dsh) or OpenAI's Codex CLI (codex, #9621).",
)
@click.option(
    "--watch/--no-watch",
    default=True,
    show_default=True,
    help="Print each step of the session as it happens (#8420).",
)
@click.option("--result", type=click.Path(path_type=Path), required=True, help="The JSON result.")
@click.option("--log", type=click.Path(path_type=Path), required=True, help="Its stderr.")
@click.option("--ledger", type=click.Path(path_type=Path), required=True, help="Its costs ledger.")
def _claude_session(driver, max_turns, provider, tools, harness, watch, result, log, ledger):
    """Run one headless Claude Code session on the prompt read from stdin, in this folder.

    It exits with claude's exit code. scripts/experiment-loop.sh (experiments and issues)
    and `explain --run` start their sessions this way (openinterpretability/claude_sessions.py).

    \f
    Args:
        driver: The session's model.
        max_turns: Its turns at most, or 0 for no limit.
        provider: A provider profile, or "".
        tools: The tool profile, a key of ``TOOLS``.
        harness: ``claude``, ``agy`` or ``codex``.
        watch: Stream the session and print its steps.
        result: Where the JSON result goes.
        log: Where stderr goes.
        ledger: The costs ledger.
    """
    prompt = click.get_text_stream("stdin").read()
    if harness != "claude" and provider:
        raise click.UsageError(f"--provider sets Claude Code's API; {harness} has its own models.")
    if harness == "dsh" and driver == DRIVER:
        driver = "deepseek-flash"
    session = Session(driver, max_turns, provider, tools, stream=watch, harness=harness)
    echo = (lambda line: click.echo(line)) if watch else None
    raise SystemExit(session.run(prompt, Path.cwd(), result, log, ledger, echo))

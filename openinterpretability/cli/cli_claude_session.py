"""``open-interpretability claude-session``: one headless Claude Code session (#5831)."""

from __future__ import annotations

from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.sessions.claude_sessions import DRIVER, MAX_TURNS, TOOLS, Session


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
    and `explain --run` start their sessions this way
    (openinterpretability/sessions/claude_sessions.py).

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


@cli.command(name="session-failure")
@click.argument("result", type=click.Path(path_type=Path))
@click.argument("log", type=click.Path(path_type=Path))
@click.option("--harness", required=True, help="The harness that ran the session.")
@click.option("--driver", default="", help="Its model.")
@click.option("--log-dir", type=click.Path(path_type=Path), required=True, help="logs/loop.")
def _session_failure(result, log, harness, driver, log_dir):
    """Check a finished session for a refusal or an authentication error (#15753).

    On a failure it appends a line to LOG_DIR/failures.jsonl and prints `<kind> <next
    harness>`, with `none` when no harness is left. It prints nothing and exits 0 when the
    session did not fail so. It exits 3 on a failure.

    \f
    Args:
        result: The session's JSON result.
        log: Its stderr log.
        harness: The harness that ran it.
        driver: Its model.
        log_dir: The loop's log folder.
    """
    import os
    import shutil

    from openinterpretability.core.runtime import session_failures as sf

    found = sf.classify(result, log)
    if found is None:
        return
    kind, detail = found
    sf.record(log_dir, kind, detail, harness, driver)
    bins = {name: os.environ.get(f"{name.upper()}_BIN", name) for name in sf.HARNESS_ORDER}
    installed = [name for name in sf.HARNESS_ORDER if shutil.which(bins[name])]
    click.echo(f"{kind} {sf.next_harness(harness, installed) or 'none'}")
    raise SystemExit(3)

"""``open-interpretability ask``: one agent answers a prompt under another provider (#8425).

A Claude Code session talks to one API, so every subagent of a DeepSeek-driven session is
DeepSeek. To have another model review, the driver runs this command. It starts a headless
Claude Code session under ``--provider`` (``provider exec``), in which the named agent from
``.claude/agents/`` answers the prompt file. No LiteLLM model and no extra API key are used.
"""

from __future__ import annotations

import os
from pathlib import Path

import click

from openinterpretability.cli import cli

ASK_TURNS = 40  # a reviewer answers in a handful of turns; this bounds a runaway


def ask_prompt(agent: str, prompt: Path) -> str:
    """The session's instructions: hand ``prompt`` to ``agent``, then stop.

    Args:
        agent: An agent in ``.claude/agents/``.
        prompt: The prompt file.

    Returns:
        The text the session reads.

    Examples:
        >>> ask_prompt("neuron-reviewer", Path("ex/review.prompt.md")).splitlines()[0]
        'Ask the `neuron-reviewer` subagent to answer ex/review.prompt.md.'
    """
    return (
        f"Ask the `{agent}` subagent to answer {prompt}.\n"
        "Give it only that path. It writes the answer file that the prompt names.\n"
        "Don't answer the prompt yourself and don't change other files. When the subagent "
        "is done, stop.\nEnd your reply with one line: RESULT: <the answer file's path>"
    )


@cli.command(name="ask")
@click.option("--provider", required=True, help="The provider profile the session runs under.")
@click.option("--agent", required=True, help="The agent in .claude/agents/ that answers.")
@click.option("--max-turns", default=ASK_TURNS, show_default=True, type=click.IntRange(1))
@click.argument("prompt", type=click.Path(exists=True, dir_okay=False, path_type=Path))
def _ask(provider, agent, max_turns, prompt):
    """Answer PROMPT with AGENT, in a headless Claude Code session under PROVIDER.

    It prints `model: external/<id>`, the model to record for the answer. The session's
    result goes to PROMPT's folder as <stem>.session.json, and its stderr to <stem>.session.log.

    \\f
    Args:
        provider: The provider profile.
        agent: The answering agent.
        max_turns: The session's turns at most.
        prompt: The prompt file.
    """
    from openinterpretability import providers
    from openinterpretability.claude_sessions import COSTS_ENV, Session

    try:
        profile = providers.load(provider)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--provider") from exc
    stem = prompt.with_name(prompt.name.removesuffix(".prompt.md").removesuffix(".md"))
    result = stem.with_name(stem.name + ".session.json")
    log = stem.with_name(stem.name + ".session.log")
    ledger = Path(os.environ.get(COSTS_ENV) or stem.with_name(stem.name + ".costs.jsonl"))
    session = Session(profile.model, max_turns, provider, rules=False)
    code = session.run(ask_prompt(agent, prompt), Path.cwd(), result, log, ledger)
    click.echo(f"model: external/{profile.driver}")
    raise SystemExit(code)

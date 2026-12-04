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
from openinterpretability.core.agent_names import EXTERNAL_PREFIX, canonical_agent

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
    click.echo(f"model: {EXTERNAL_PREFIX}{canonical_agent(profile.driver)}")
    if code == 0:
        record_usage(result)
    raise SystemExit(code)


def record_usage(result: Path) -> None:
    """Write the answer's usage file from the session's subagent transcript (#9215).

    A driving session ran ``open-interpretability usage`` after each subagent. With no
    driving session, ``ask`` does it. The session's JSON result names its ``session_id``,
    and its subagent's transcript is in that session's folder. The answer is the file
    that the session's ``RESULT:`` line names. When either is missing, ``ask`` says so and
    goes on: the answer is still valid, only without its tokens and cost.

    Args:
        result: The session's JSON result.
    """
    import json

    from openinterpretability.claude_sessions import result_line, session_text
    from openinterpretability.cli_costs import write_usage
    from openinterpretability.core.transcripts import claude_dir

    named = result_line(session_text(result))
    answer = Path(named) if named else None
    try:
        session_id = json.loads(result.read_text()).get("session_id")
    except (OSError, ValueError, AttributeError):
        session_id = None
    found = (
        sorted(claude_dir().glob(f"projects/*/{session_id}/subagents/agent-*.jsonl"),
               key=lambda p: p.stat().st_mtime)
        if session_id else []
    )  # fmt: skip
    if answer is None or not answer.is_file() or not found:
        click.echo(f"No usage recorded: no answer file or subagent transcript in {result}",
                   err=True)  # fmt: skip
        return
    write_usage(found[-1], answer)

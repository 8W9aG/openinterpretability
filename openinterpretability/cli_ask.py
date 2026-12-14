"""``open-interpretability ask``: one agent answers a prompt under another provider (#8425).

A Claude Code session talks to one API, so every subagent of a DeepSeek-driven session is
DeepSeek. To have another model review, the driver runs this command. It starts a headless
Claude Code session under ``--provider`` (``provider exec``), in which the named agent from
``.claude/agents/`` answers the prompt file. No LiteLLM model and no extra API key are used.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.core.agent_names import EXTERNAL_PREFIX, canonical_agent

ASK_TURNS = 40  # a reviewer answers in a handful of turns; this bounds a runaway
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]+$")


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
    model = f"{EXTERNAL_PREFIX}{canonical_agent(profile.driver)}"
    # A reviewer needs no tools, so one API call answers its whole prompt (#9977). A proposer
    # measures its drafts with commands, so it needs a session.
    if agent == "neuron-reviewer" and _answered_directly(profile, prompt):
        click.echo(f"model: {model}")
        return
    stem = prompt.with_name(prompt.name.removesuffix(".prompt.md").removesuffix(".md"))
    result = stem.with_name(stem.name + ".session.json")
    log = stem.with_name(stem.name + ".session.log")
    ledger = Path(os.environ.get(COSTS_ENV) or stem.with_name(stem.name + ".costs.jsonl"))
    tools = "ask" if agent.endswith("-proposer") else "ask-readonly"
    session = Session(profile.model, max_turns, provider, rules=False, tools=tools)
    code = session.run(ask_prompt(agent, prompt), Path.cwd(), result, log, ledger)
    click.echo(f"model: {model}")
    if code == 0:
        record_usage(result, agent=agent)
    raise SystemExit(code)


def _answered_directly(profile, prompt: Path) -> bool:
    """Answer a reviewer's ``prompt`` with one API call, when the provider has one (#9977).

    Args:
        profile: The provider profile.
        prompt: The prompt file.

    Returns:
        False when a session has to answer. The reason is printed if a call failed.
    """
    from openinterpretability import ask_direct

    if not ask_direct.supported(profile):
        return False
    try:
        path = ask_direct.answer(profile, prompt)
    except ask_direct.DirectError as exc:
        click.echo(f"The direct call failed, so a session answers: {exc}", err=True)
        return False
    click.echo(f"{profile.name} answered {path} with a direct call")
    return True


def _session_id(result: Path) -> str | None:
    """Read a valid session identifier from ``result``, or None.

    Args:
        result: The session's JSON result.

    Returns:
        The session identifier when it matches ``[A-Za-z0-9_-]+``, else None.
    """
    import json

    try:
        raw = json.loads(result.read_text()).get("session_id")
    except (OSError, ValueError, AttributeError):
        return None
    return raw if isinstance(raw, str) and _SESSION_ID.fullmatch(raw) else None


def record_usage(result: Path, agent: str | None = None) -> None:
    """Write the answer's usage file from the session's subagent transcripts (#9215).

    A driving session ran ``open-interpretability usage`` after each subagent. With no
    driving session, ``ask`` does it. The session's JSON result names its ``session_id``,
    and its subagent transcripts sit in that session's folder. The answer is confined to
    ``result``'s folder. For reviewer sessions, probe files in that folder are still audited
    when ``RESULT:`` is absent or points elsewhere.

    Args:
        result: The session's JSON result.
        agent: The answering agent's name, when known.
    """
    from openinterpretability.claude_sessions import result_line, session_text
    from openinterpretability.cli_costs import write_usage
    from openinterpretability.core.paths import PROBES_SUFFIX
    from openinterpretability.core.transcripts import claude_dir

    named = result_line(session_text(result))
    root = result.parent.resolve()
    # Keep usage writes inside the session result's folder, and audit every sibling probe file
    # when a reviewer session omits or redirects RESULT:.
    answer = Path(named) if named else None
    if answer is not None and not answer.resolve().is_relative_to(root):
        answer = None
    sid = _session_id(result)
    found = (
        sorted(
            claude_dir().glob(f"projects/*/{sid}/subagents/agent-*.jsonl"),
            key=lambda p: p.stat().st_mtime,
        )
        if sid is not None
        else []
    )
    targets = [answer] if answer is not None and answer.is_file() else []
    if agent == "neuron-reviewer" or not targets:
        for probes in sorted(result.parent.glob(f"*{PROBES_SUFFIX}")):
            if probes.is_file() and probes not in targets:
                targets.append(probes)
    if not targets or not found:
        click.echo(
            f"No usage recorded: no answer file or subagent transcript in {result}", err=True
        )
        return
    for target in targets:
        write_usage(found[-1], target, extra_transcripts=found[:-1])

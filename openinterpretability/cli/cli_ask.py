"""``open-interpretability ask``: one agent answers a prompt under another provider (#8425).

A Claude Code session talks to one API, so every subagent of a DeepSeek-driven session is
DeepSeek. To have another model review, the driver runs this command. It starts a headless
Claude Code session under ``--provider`` (``provider exec``), in which the named agent from
``.claude/agents/`` answers the prompt file. No LiteLLM model and no extra API key are used.
"""

from __future__ import annotations

import importlib
import json
import os
import re
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.core.agent_names import EXTERNAL_PREFIX, canonical_agent

ASK_TURNS = 40  # a reviewer answers in a handful of turns; this bounds a runaway
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_AGENT_SCHEMAS: dict[str, tuple[str, str]] = {
    "neuron-reviewer": ("openinterpretability.agents.reviewer", "ProbeSet"),
    "neuron-proposer": ("openinterpretability.agents.proposer", "HypothesisDraft"),
    "answer-proposer": ("openinterpretability.core.records.answer_records", "AnswerClaim"),
    "answer-reviewer": ("openinterpretability.core.records.answer_records", "AnswerProbes"),
    "explanation-narrator": ("openinterpretability.agents.narrator", "Narrative"),
}
_JUDGE_SCHEMAS: dict[str, tuple[str, str]] = {
    ".detection.json": ("openinterpretability.agents.judge", "DetectionAnswer"),
    ".fuzzing.json": ("openinterpretability.agents.judge", "FuzzingAnswer"),
}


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
    from openinterpretability.core.runtime import session_failures
    from openinterpretability.sessions import providers
    from openinterpretability.sessions.claude_sessions import COSTS_ENV, Session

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
    if failed := session_failures.classify(result, log):  # fail fast, no retry (#15753)
        kind, detail = failed
        session_failures.record(log.parent, kind, detail, "ask:" + provider, profile.model)
        click.echo(f"{provider} {kind}: {detail}. Do not retry it; use another provider.", err=True)
        raise SystemExit(session_failures.ASK_EXIT)
    if code == 0:
        record_usage(result, agent=agent, prompt=prompt)
        answer = _session_answer(result, agent=agent, prompt=prompt)
        if error := validate_answer(answer, agent):
            click.echo(error, err=True)
            code = 1
    raise SystemExit(code)


def _answered_directly(profile, prompt: Path) -> bool:
    """Answer a reviewer's ``prompt`` with one API call, when the provider has one (#9977).

    Args:
        profile: The provider profile.
        prompt: The prompt file.

    Returns:
        False when a session has to answer. The reason is printed if a call failed.
    """
    from openinterpretability.sessions import ask_direct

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
    try:
        raw = json.loads(result.read_text()).get("session_id")
    except (OSError, ValueError, AttributeError):
        return None
    return raw if isinstance(raw, str) and _SESSION_ID.fullmatch(raw) else None


def _answer_from_prompt(prompt: Path, root: Path) -> Path | None:
    """Read the answer path from ``prompt``'s ``# Response`` section inside ``root``.

    Args:
        prompt: The prompt file.
        root: The resolved folder that confines the answer path.

    Returns:
        The answer path when named in ``prompt`` and inside ``root``, else None.
    """
    from openinterpretability.sessions.ask_direct import RESPONSE

    try:
        found = RESPONSE.search(prompt.read_text())
    except OSError:
        return None
    if found is None:
        return None
    path = Path(found[1])
    return path if path.resolve().is_relative_to(root) else None


def _own_probes(result: Path) -> Path:
    """Return the reviewer's own probes path from ``result``'s prompt stem only (#13318).

    Args:
        result: The session's JSON result, ``<stem>.session.json`` or ``<stem>.check.session.json``.

    Returns:
        ``<stem>.probes.json`` in ``result``'s folder.
    """
    from openinterpretability.core.paths import PROBES_SUFFIX

    stem = result.name.removesuffix(".session.json").removesuffix(".check")
    return result.with_name(stem + PROBES_SUFFIX)


def _session_answer(
    result: Path, agent: str | None = None, prompt: Path | None = None
) -> Path | None:
    """Resolve the single answer file for this session, never a sibling prompt's file (#13318).

    Args:
        result: The session's JSON result.
        agent: The answering agent's name, when known.
        prompt: The prompt file, when available.

    Returns:
        The answer file's path inside ``result``'s folder, or None.
    """
    from openinterpretability.sessions.claude_sessions import result_line, session_text

    root = result.parent.resolve()
    if prompt is not None:
        planned = _answer_from_prompt(prompt, root)
        if planned is not None:
            return planned
    if agent == "neuron-reviewer":
        return _own_probes(result)
    named = result_line(session_text(result))
    if named:
        path = Path(named)
        if path.resolve().is_relative_to(root):
            return path
    own = _own_probes(result)
    return own if own.is_file() else None


def _answer_schema(agent: str, answer: Path | None):
    """Return the Pydantic schema class for ``agent``'s answer, or None.

    Args:
        agent: The answering agent's name.
        answer: The answer file path, used to distinguish judge tasks.

    Returns:
        The schema class, or None when ``agent`` has no registered schema.
    """
    target = _AGENT_SCHEMAS.get(agent)
    if target is None and agent == "explanation-judge" and answer is not None:
        target = next((v for s, v in _JUDGE_SCHEMAS.items() if answer.name.endswith(s)), None)
    if target is None:
        return None
    module, name = target
    return getattr(importlib.import_module(module), name)


def _extract_json(raw: str) -> str | None:
    """Extract the first JSON object from ``raw``, or None when none parses.

    Args:
        raw: Raw text read from an answer file.

    Returns:
        The sliced JSON object string, or None.
    """
    start = raw.find("{")
    if start < 0:
        return None
    try:
        _, end = json.JSONDecoder().raw_decode(raw, start)
    except ValueError:
        return None
    return raw[start:end]


def validate_answer(answer: Path | None, agent: str) -> str | None:
    """Validate ``answer`` against ``agent``'s schema, with one cheap repair (#13318).

    Strips text before the opening brace or after the closing brace when the raw file fails
    to parse or validate. Rewrites ``answer`` when that repair produces a valid object.

    Args:
        answer: The session's answer file, or None when none was found.
        agent: The answering agent's name.

    Returns:
        None when ``answer`` is valid or ``agent`` has no schema, else an error message.
    """
    schema = _answer_schema(agent, answer)
    if schema is None:
        return None
    if answer is None or not answer.is_file():
        return f"Invalid {agent} answer: {answer or 'answer file'} was not written"
    raw = answer.read_text()
    try:
        schema.model_validate_json(raw)
        return None
    except ValueError as exc:
        problem = exc
        # Try one cheap repair (strip stray text around the JSON object) before failing.
        repaired = _extract_json(raw)
        if repaired is not None:
            try:
                parsed = schema.model_validate_json(repaired)
            except ValueError as repair_exc:
                problem = repair_exc
            else:
                answer.write_text(parsed.model_dump_json(indent=2) + "\n")
                click.echo(f"Repaired {answer}: stripped extra text around the JSON", err=True)
                return None
        return f"Invalid {agent} answer in {answer}: {problem}"


def record_usage(result: Path, agent: str | None = None, prompt: Path | None = None) -> None:
    """Write the answer's usage file from the session's subagent transcripts (#9215, #13318).

    A driving session ran ``open-interpretability usage`` after each subagent. With no
    driving session, ``ask`` does it. The session's JSON result names its ``session_id``,
    and its subagent transcripts sit in that session's folder. The answer comes from
    the session's own prompt name and stays inside ``result``'s folder. Concurrent
    sessions in one folder therefore never write each other's usage files.

    Args:
        result: The session's JSON result.
        agent: The answering agent's name, when known.
        prompt: The prompt file, when available.
    """
    from openinterpretability.cli.cli_costs import write_usage
    from openinterpretability.core.records.transcripts import claude_dir

    answer = _session_answer(result, agent=agent, prompt=prompt)
    sid = _session_id(result)
    found = (
        sorted(
            claude_dir().glob(f"projects/*/{sid}/subagents/agent-*.jsonl"),
            key=lambda p: p.stat().st_mtime,
        )
        if sid is not None
        else []
    )
    if answer is None or not answer.is_file() or not found:
        click.echo(
            f"No usage recorded: no answer file or subagent transcript in {result}", err=True
        )
        return
    write_usage(found[-1], answer, extra_transcripts=found[:-1])

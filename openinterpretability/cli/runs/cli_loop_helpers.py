"""Private helpers for :mod:`openinterpretability.cli.runs.cli_loop`."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import click

from openinterpretability.core.agent_names import EXTERNAL_PREFIX
from openinterpretability.explain.running import explain_slots


def _api_model(_ctx, param, value: str) -> str:
    """Refuse ``external/<name>``: nobody is there to answer its prompt files.

    Args:
        _ctx: Click context (unused).
        param: Click parameter metadata for error reporting.
        value: Model string passed on the command line.
    """
    if value.startswith(EXTERNAL_PREFIX):
        raise click.BadParameter(
            f"{value} needs someone to answer prompt files; use scripts/experiment-loop.sh, "
            "which drives Claude Code subagents, or give a LiteLLM model.",
            param=param,
        )
    return value


def _resolve_agents(proposer, reviewer, provider, ask_provider, ask_reviewer, judge_model,
                    batch_size, ask_mock, ask_session):  # fmt: skip
    """Resolve ``(proposer, reviewer, asks)`` from CLI agent options.

    With no option that names an agent, the pair comes from the keys that are available
    (:func:`openinterpretability.sessions.default_agents.choose`, #10128). ``--batch`` can't run
    ``--ask`` agents, so it still needs its models named.

    Args:
        proposer: ``--proposer``.
        reviewer: ``--reviewer``.
        provider: ``--provider``.
        ask_provider: ``--ask``.
        ask_reviewer: ``--ask-reviewer``.
        judge_model: ``--judge-model``.
        batch_size: ``--batch``.
        ask_mock: ``--ask-mock-reviewer``.
        ask_session: ``--ask-session-proposer``.

    Returns:
        ``(proposer, reviewer, asks)``.

    Raises:
        click.UsageError: Incompatible agent options were given, or no option names an
            agent and no default provider has a key.
    """
    if not (proposer or reviewer or provider or ask_provider or ask_reviewer or batch_size):
        ask_provider, ask_reviewer = _default_pair()
    if ask_provider:
        if proposer or reviewer or provider or batch_size:
            raise click.UsageError(
                "--ask runs the agents in sessions: drop --proposer, --reviewer, --provider "
                "and --batch"
            )
        asks = _asks(ask_provider, ask_reviewer or ask_provider, judge_model, ask_mock, ask_session)
        return _asked_model(asks.proposer), _asked_model(asks.reviewer), asks
    if ask_reviewer:
        raise click.UsageError("--ask-reviewer needs --ask")
    if ask_mock:
        raise click.UsageError("--ask-mock-reviewer needs --ask")
    if ask_session:
        raise click.UsageError("--ask-session-proposer needs --ask")
    return (*_models(proposer, reviewer, provider), None)


def _default_pair() -> tuple[str, str]:
    """Choose the default provider pair, and print it with the reason (#10128).

    Returns:
        The proposer's and the reviewer's provider profiles.

    Raises:
        click.UsageError: No default provider has a key.
    """
    from openinterpretability.sessions import default_agents

    try:
        pair = default_agents.choose()
    except ValueError as error:
        raise click.UsageError(
            f"{error}, or give --ask, --provider, or --proposer and --reviewer"
        ) from None
    click.echo(default_agents.describe(pair))
    return pair.proposer, pair.reviewer


def _shared_draws(plan_next, shared: explain_slots.SharedDraws, limit: int):
    """Wrap ``plan_next`` so parallel ``loop`` slots share holds and ``--max`` (#9224).

    Args:
        plan_next: Planner draw callable.
        shared: Shared state for the parallel run.
        limit: Shared ``--max`` cap across all slots, or 0 for no cap.

    Returns:
        A draw callable with the same signature as ``plan_next``.
    """
    from openinterpretability.loops.experiment_loop import Finished, draw_slug

    def draw(wiki_dir: Path, *, epsilon: float = 0.7, claims=(), **kwargs):
        """Lock shared state, enforce ``limit``, and hold the drawn unit.

        Args:
            wiki_dir: Registry directory.
            epsilon: Exploration probability.
            claims: Units already claimed by open PRs.
            **kwargs: Extra keyword arguments forwarded to ``plan_next``.
        """
        stop = None
        with shared.locked() as state:
            if limit and state["started"] >= limit:
                shared.release(state)
                stop = f"ran {state['started']} experiments."
            else:
                # Pass active holds from peer slots as claims so two slots never draw one unit.
                held = shared.others(state)
                plan = plan_next(wiki_dir, epsilon=epsilon, claims=(*claims, *held), **kwargs)
                shared.take(state, draw_slug(plan.choice) or "")
        if stop is not None:
            raise Finished(stop)
        return plan

    return draw


def _resume_command(
    resume_dir: Path,
    proposer,
    reviewer,
    provider,
    ask_provider,
    ask_reviewer,
    batch_size,
    ask_mock,
    ask_session,
) -> None:
    """Resume a stopped ``--ask`` run in ``resume_dir``, rejecting incompatible options (#9215).

    Args:
        resume_dir: The exchange directory holding ``run.json``.
        proposer: ``--proposer`` option value.
        reviewer: ``--reviewer`` option value.
        provider: ``--provider`` option value.
        ask_provider: ``--ask`` option value.
        ask_reviewer: ``--ask-reviewer`` option value.
        batch_size: ``--batch`` option value.
        ask_mock: ``--ask-mock-reviewer`` option value.
        ask_session: ``--ask-session-proposer`` option value.
    """
    from openinterpretability.loops.experiment_loop import LoopError
    from openinterpretability.loops.experiment_run import resume_run

    # The saved run names its own agents, so an option that names others would be ignored.
    if any(
        (
            proposer,
            reviewer,
            provider,
            ask_provider,
            ask_reviewer,
            batch_size,
            ask_mock,
            ask_session,
        )
    ):
        raise click.UsageError(
            "--resume replays the saved run: drop --proposer, --reviewer, --provider, "
            "--ask, --ask-reviewer, --ask-mock-reviewer, --ask-session-proposer and --batch"
        )
    try:
        resume_run(resume_dir)
    except LoopError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"Resumed {resume_dir}.")


def _asks(proposer: str, reviewer: str, judge: str, mock: str, session: bool):
    """The ``--ask`` providers and the judge, checked before the loop starts (#9215).

    Args:
        proposer: The proposer's provider.
        reviewer: The reviewer's provider.
        judge: ``--judge-model``, or "" for Jev when a TypeSafe key is found.
        mock: The mock reviewer's provider, or "" for the proposer's.
        session: Whether the proposer answers in a Claude Code session.

    Returns:
        An :class:`~openinterpretability.loops.experiment_run.Asks`.

    Raises:
        click.UsageError: A provider is unknown, or no judge model is found.
    """
    from openinterpretability.agents.jev import API_KEY_ENV, resolve_judge
    from openinterpretability.loops.experiment_run import Asks
    from openinterpretability.sessions import providers

    for name in (proposer, reviewer, mock or proposer):
        try:
            providers.load(name)
        except ValueError as error:
            raise click.UsageError(str(error)) from None
    chosen = resolve_judge(judge or "auto")
    if chosen is None:
        raise click.UsageError(
            f"--ask needs a judge model: set {API_KEY_ENV} for Jev, or give --judge-model"
        )
    return Asks(proposer, reviewer, chosen, mock, session)


def _asked_model(provider: str) -> str:
    """The model that ``ask`` records for ``provider``: ``external/<canonical driver>``.

    The loop compares it with a record's proposer, to draw again a review that the
    reviewer can't do independently.

    Args:
        provider: The provider profile.

    Returns:
        The model name.
    """
    from openinterpretability.core.agent_names import canonical_agent
    from openinterpretability.sessions import providers

    return EXTERNAL_PREFIX + canonical_agent(providers.load(provider).driver)


def _models(proposer: str, reviewer: str, provider: str) -> tuple[str, str]:
    """The proposer and reviewer, filled from the provider's profile, whose key it exports.

    Args:
        proposer: Explicit proposer model name, or empty string.
        reviewer: Explicit reviewer model name, or empty string.
        provider: Provider profile name from ``providers.toml``, or empty string.
    """
    if provider:
        from openinterpretability.sessions import providers

        try:
            profile = providers.load(provider)
        except ValueError as error:
            raise click.UsageError(str(error)) from None
        if not profile.litellm_model and not (proposer and reviewer):
            raise click.UsageError(
                f"{provider} has no LiteLLM model; give --proposer and --reviewer"
            )
        proposer, reviewer = proposer or profile.litellm_model, reviewer or profile.litellm_model
        os.environ.update(providers.litellm_env(profile))
    if not (proposer and reviewer):
        raise click.UsageError("give --proposer and --reviewer, or a --provider")
    return proposer, reviewer


def _git(*args: str) -> str:
    """Run git in the current directory and return its stdout.

    Args:
        *args: Arguments passed to the ``git`` executable.
    """
    done = subprocess.run(["git", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise click.ClickException(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()

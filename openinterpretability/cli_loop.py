"""Run experiments back to back from the CLI, with no Claude session.

The command is ``open-interpretability loop``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import click

from openinterpretability import explain_slots
from openinterpretability.cli import cli
from openinterpretability.core.agent_names import EXTERNAL_PREFIX


def _api_model(_ctx, param, value: str) -> str:
    """Refuse ``external/<name>``: nobody is there to answer its prompt files."""
    if value.startswith(EXTERNAL_PREFIX):
        raise click.BadParameter(
            f"{value} needs someone to answer prompt files; use scripts/experiment-loop.sh, "
            "which drives Claude Code subagents, or give a LiteLLM model.",
            param=param,
        )
    return value


@cli.command(name="loop")
@click.option(
    "--proposer", default="", callback=_api_model,
    help="LiteLLM proposer model. Default: the --provider profile's model.",
)  # fmt: skip
@click.option(
    "--reviewer",
    default="",
    callback=_api_model,
    help="LiteLLM reviewer model. A review draw of this model's own record is drawn again. "
    "Default: the --provider profile's model.",
)
@click.option(
    "--provider",
    default="",
    help="A profile in openinterpretability/data/providers.toml (docs/providers.md): its LiteLLM "
    "model and its API key, read from the environment or the keychain.",
)
@click.option(
    "--judge-model",
    default="",
    callback=_api_model,
    help="Optional judge model override (e.g., typesafe/jev-latest, #8212). Default: the reviewer.",
)
@click.option(
    "--ask",
    "ask_provider",
    default="",
    help="A provider whose Claude Code sessions answer as the neuron-proposer and the "
    "neuron-reviewer (`open-interpretability ask`), with no driving session (#9215). "
    "Not with --proposer, --reviewer, --provider or --batch.",
)
@click.option(
    "--ask-reviewer",
    default="",
    help="With --ask: another provider for the reviewer's sessions. Default: --ask's.",
)
@click.option(
    "--resume",
    "resume_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Resume a stopped --ask run from its exchange folder, skipping finished steps (#9215).",
)
@click.option(
    "--max",
    "max_experiments",
    default=0,
    show_default=True,
    help="Stop after N experiments; 0 runs until stopped.",
)
@click.option(
    "--epsilon",
    default=0.7,
    show_default=True,
    type=click.FloatRange(0, 1),
    help="Exploration probability, as in `open-interpretability next`.",
)
@click.option(
    "--corpus",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Scan corpus. Default: each new scan builds a fresh `mixed` corpus.",
)
@click.option(
    "--worktree",
    type=click.Path(file_okay=False, path_type=Path),
    help="Worktree to run in. Default: ../<repo>-loop, created if missing.",
)
@click.option(
    "--one-heavy-job",
    is_flag=True,
    help="Queue behind a machine-wide lock before loading the model (openinterpretability/core/"
    "heavy_lock.py). The loop keeps its model loaded, so it holds the lock until it ends.",
)
@click.option(
    "--max-failures",
    default=3,
    show_default=True,
    type=click.IntRange(1),
    help="Stop after this many failed experiments in a row.",
)
@click.option(
    "--until-verified/--no-until-verified", "until_verified", default=None,
    help="Keep each draw on its unit until VERIFIED, or never. Default: a seeded chance "
    "per draw (until_verified.UNTIL_VERIFIED_SHARE). All turns go on one PR (#4485).",
)  # fmt: skip
@click.option("--max-turns", default=3, show_default=True, type=click.IntRange(1),
              help="Turns of an until-verified draw, at most.")  # fmt: skip
@click.option("--batch", "batch_size", default=0, type=click.IntRange(0),
              help="Land this many experiments in one PR, each claimed by a branch and no PR "
              "(#8213). Each draw takes one turn. Default: 0, one PR per experiment.")  # fmt: skip
@click.option("--batch-minutes", default=0.0, type=click.FloatRange(0),
              help="With --batch, also open the PR this many minutes after the batch's first "
              "experiment. Default: 0, no time limit.")  # fmt: skip
@click.option(
    "--parallel", default=1, show_default=True, type=click.IntRange(1), is_flag=False,
    flag_value=explain_slots.DEFAULT_PARALLEL,
    help="Experiments at once, sharing one model worker (default with bare --parallel: "
    f"{explain_slots.DEFAULT_PARALLEL}; #9224). --max counts across all slots.",
)  # fmt: skip
def loop_command(
    proposer,
    reviewer,
    provider,
    judge_model,
    ask_provider,
    ask_reviewer,
    resume_dir,
    max_experiments,
    epsilon,
    corpus,
    worktree,
    one_heavy_job,
    max_failures,
    until_verified,
    max_turns,
    batch_size,
    batch_minutes,
    parallel,
):
    """Run experiments back to back: draw, claim, audit, review, post and land each one.

    Each runs in a detached worktree reset to origin/main. A model loads once for the
    whole loop. Logs go to logs/loop/, one per experiment, and each prints a RESULT line.
    The loop honours `open-interpretability pause` and the stop file of scripts/experiment-loop.sh.
    """
    import sys

    from openinterpretability.planner import plan_next

    if parallel > 1:
        if resume_dir is not None or worktree is not None or batch_size:
            raise click.UsageError("--parallel can't go with --resume, --worktree or --batch")
        raise SystemExit(explain_slots.run_slots(parallel, sys.argv, prefix="loop-run"))
    if resume_dir is not None:
        _resume_command(resume_dir, proposer, reviewer, provider, ask_provider, ask_reviewer,
                        batch_size)  # fmt: skip
        return
    proposer, reviewer, asks = _resolve_agents(
        proposer, reviewer, provider, ask_provider, ask_reviewer, judge_model, batch_size
    )
    shared = explain_slots.from_env()
    if shared is not None:
        worktree = worktree or explain_slots.slot_worktree()
        plan_next = _shared_draws(plan_next, shared, max_experiments)
        max_experiments = 0
    options = (max_experiments, epsilon, corpus, worktree, one_heavy_job, max_failures)
    batch = None
    if batch_size:
        from openinterpretability.loop_batch import Batch

        batch = Batch(batch_size, batch_minutes)
    turns = {"until_verified": until_verified, "max_turns": max_turns}
    extra = {"judge": judge_model} if judge_model else {}
    raise SystemExit(
        run_loop(proposer, reviewer, plan_next, *options, **turns, batch=batch, asks=asks,
                 **extra)
    )  # fmt: skip


def _resolve_agents(proposer, reviewer, provider, ask_provider, ask_reviewer, judge_model,
                    batch_size):  # fmt: skip
    """Resolve ``(proposer, reviewer, asks)`` from CLI agent options.

    Args:
        proposer: ``--proposer``.
        reviewer: ``--reviewer``.
        provider: ``--provider``.
        ask_provider: ``--ask``.
        ask_reviewer: ``--ask-reviewer``.
        judge_model: ``--judge-model``.
        batch_size: ``--batch``.

    Returns:
        ``(proposer, reviewer, asks)``.

    Raises:
        click.UsageError: Incompatible agent options were given.
    """
    if ask_provider:
        if proposer or reviewer or provider or batch_size:
            raise click.UsageError(
                "--ask runs the agents in sessions: drop --proposer, --reviewer, --provider "
                "and --batch"
            )
        asks = _asks(ask_provider, ask_reviewer or ask_provider, judge_model)
        return _asked_model(asks.proposer), _asked_model(asks.reviewer), asks
    if ask_reviewer:
        raise click.UsageError("--ask-reviewer needs --ask")
    return (*_models(proposer, reviewer, provider), None)


def _shared_draws(plan_next, shared: explain_slots.SharedDraws, limit: int):
    """Wrap ``plan_next`` so parallel ``loop`` slots share holds and ``--max`` (#9224).

    Args:
        plan_next: Planner draw callable.
        shared: Shared state for the parallel run.
        limit: Shared ``--max`` cap across all slots, or 0 for no cap.

    Returns:
        A draw callable with the same signature as ``plan_next``.
    """
    from openinterpretability.experiment_loop import Finished, draw_slug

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
    resume_dir: Path, proposer, reviewer, provider, ask_provider, ask_reviewer, batch_size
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
    """
    from openinterpretability.experiment_loop import LoopError
    from openinterpretability.experiment_run import resume_run

    if any((proposer, reviewer, provider, ask_provider, ask_reviewer, batch_size)):
        raise click.UsageError(
            "--resume replays the saved run: drop --proposer, --reviewer, --provider, "
            "--ask, --ask-reviewer and --batch"
        )
    try:
        resume_run(resume_dir)
    except LoopError as exc:
        raise click.ClickException(str(exc)) from None
    click.echo(f"Resumed {resume_dir}.")


def _asks(proposer: str, reviewer: str, judge: str):
    """The ``--ask`` providers and the judge, checked before the loop starts (#9215).

    Args:
        proposer: The proposer's provider.
        reviewer: The reviewer's provider.
        judge: ``--judge-model``, or "" for Jev when a TypeSafe key is found.

    Returns:
        An :class:`~openinterpretability.experiment_run.Asks`.

    Raises:
        click.UsageError: A provider is unknown, or no judge model is found.
    """
    from openinterpretability import providers
    from openinterpretability.agents.jev import API_KEY_ENV, resolve_judge
    from openinterpretability.experiment_run import Asks

    for name in (proposer, reviewer):
        try:
            providers.load(name)
        except ValueError as error:
            raise click.UsageError(str(error)) from None
    chosen = resolve_judge(judge or "auto")
    if chosen is None:
        raise click.UsageError(
            f"--ask needs a judge model: set {API_KEY_ENV} for Jev, or give --judge-model"
        )
    return Asks(proposer, reviewer, chosen)


def _asked_model(provider: str) -> str:
    """The model that ``ask`` records for ``provider``: ``external/<canonical driver>``.

    The loop compares it with a record's proposer, to draw again a review that the
    reviewer can't do independently.

    Args:
        provider: The provider profile.

    Returns:
        The model name.
    """
    from openinterpretability import providers
    from openinterpretability.core.agent_names import canonical_agent

    return EXTERNAL_PREFIX + canonical_agent(providers.load(provider).driver)


def run_loop(
    proposer, reviewer, plan_next, max_experiments=0, epsilon=0.7, corpus=None, worktree=None,
    one_heavy_job=False, max_failures=3, out=None, until_verified=False, max_turns=3,
    local=False, sessions=None, batch=None, judge=None, asks=None,
) -> int:  # fmt: skip
    """Set up the loop's worktree, lock and runner cache, run it with ``plan_next``, and return.

    ``loop`` passes the planner's draw, and ``explain --run`` its targeted draws (#3744).
    The return value is the loop's exit code. ``out``, a dict, gets the loop as ``"loop"``,
    for its results and the reason it finished (#4474). ``until_verified`` is False by
    default, so a targeted run takes one turn per draw. ``loop`` passes its own (#4485).
    A ``local`` loop runs in the current checkout, and reads no PR claims: it makes no
    worktree, fetch, push or ``gh`` call (``explain --local``, #5827). ``sessions``
    (:class:`~openinterpretability.loop_sessions.SessionRun`) runs each draw in a headless
    Claude Code session (#5831). ``batch`` (:class:`~openinterpretability.loop_batch.Batch`)
    lands many experiments in one PR, and its last PR opens when the loop ends (#8213).
    ``judge`` overrides the judge model passed to ``verify`` (e.g., ``typesafe/jev-latest``).
    ``asks`` (:class:`~openinterpretability.experiment_run.Asks`) has each agent answer in an
    ``ask`` session, with no driving session (#9215).
    """
    import time

    from openinterpretability import runner_cache
    from openinterpretability.experiment_loop import Loop, Options
    from openinterpretability.planner_claims import unit_claims

    repo, worktree = (Path.cwd(), Path.cwd()) if local else loop_worktree(worktree)
    corpus = corpus and str(Path(corpus).resolve())
    if reviewer == proposer:
        click.echo(
            f"warning: {proposer} both proposes and reviews, so reviews are "
            "self-reviewed; pass another --reviewer for independent ones.",
            err=True,
        )
    if one_heavy_job:  # every model load in this process, and every child, takes the lock
        from openinterpretability.core.heavy_lock import ENABLE_ENV

        os.environ[ENABLE_ENV] = "1"
    runner_cache.keep()
    os.chdir(worktree)
    extra = {"judge": judge} if judge else {}
    options = Options(proposer, reviewer, epsilon, corpus, until_verified, max_turns,
                      local=local, sessions=sessions, batch=batch, asks=asks,
                      **extra)  # fmt: skip
    claims = (lambda: []) if local else unit_claims
    loop = Loop(options, repo / "logs" / "loop", max_experiments, max_failures, plan_next,
                claims, time.sleep)  # fmt: skip
    if out is not None:
        out["loop"] = loop
    try:
        return loop.run()
    finally:
        if batch is not None:  # the last batch opens however the loop ends
            batch.flush(options.pending)


def _models(proposer: str, reviewer: str, provider: str) -> tuple[str, str]:
    """The proposer and reviewer, filled from the provider's profile, whose key it exports."""
    if provider:
        from openinterpretability import providers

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


def loop_worktree(worktree: Path | None = None) -> tuple[Path, Path]:
    """The main repository, and the loop's worktree beside it, made if missing.

    The repository is found from git's common directory, so the answer is the same from
    inside the worktree, as after ``explain --run`` (#4475).
    """
    import fcntl

    common = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir"))
    repo = common.parent
    worktree = (worktree or repo.parent / f"{repo.name}-loop").resolve()
    # Serialise worktree creation and signing config across parallel slots (#9224).
    common.mkdir(parents=True, exist_ok=True)
    with open(common / "oi-worktree.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not worktree.exists():
            from openinterpretability.git_fetch import fetch_main_or_raise

            fetch_main_or_raise(click.ClickException, "git fetch failed")  # retried (#7533)
            # -f: git may still list a worktree whose folder was deleted, and then refuses the
            # path (#5965). It is a detached checkout, so -f takes no branch from elsewhere.
            _git("worktree", "add", "-f", "--detach", str(worktree), "origin/main")
        if (worktree / ".git").exists():
            from openinterpretability.signing import configure_git_signing

            configure_git_signing(worktree)
    return repo, worktree


def _git(*args: str) -> str:
    """Run git in the current directory and return its stdout."""
    done = subprocess.run(["git", *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise click.ClickException(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


@cli.command(name="loop-bug")
@click.option("--title", required=True, help="One line: what failed.")
@click.option("--command", "command_", required=True, help="The command that failed.")
@click.option(
    "--error",
    type=click.File("r"),
    default="-",
    show_default=True,
    help="A file with the error output; '-' reads stdin.",
)
@click.option("--branch", default="", help="The branch the loop was on.")
@click.option("--record", default="", help="The record or slug the experiment was about.")
@click.option("--dry-run", is_flag=True, help="Print what would be posted, and post nothing.")
def loop_bug_command(title, command_, error, branch, record, dry_run):
    """File a bug that the loop can't solve, or comment on the open issue of the same bug.

    It removes secrets, email addresses and home-directory paths first. See the
    land-experiment skill for when to use it (openinterpretability/loop_bugs.py, issue #3261).
    """
    from openinterpretability.loop_bugs import Report, file

    report = Report(title, command_, error.read(), branch, record)
    try:
        click.echo(file(report, dry_run=dry_run))
    except subprocess.CalledProcessError as failed:
        raise click.ClickException(f"gh failed: {(failed.stderr or '').strip()[-300:]}") from None

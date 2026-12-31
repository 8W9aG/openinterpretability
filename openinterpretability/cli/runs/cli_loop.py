"""Run experiments back to back from the CLI, with no Claude session.

The command is ``open-interpretability loop``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import click

from openinterpretability.cli import cli
from openinterpretability.cli.runs.cli_loop_helpers import (
    _api_model,
    _asked_model,  # noqa: F401  (re-exported)
    _git,
    _models,  # noqa: F401  (re-exported)
    _resolve_agents,
    _resume_command,
    _shared_draws,
)
from openinterpretability.explain.running import explain_slots
from openinterpretability.loops import loop_restart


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
    "Not with --proposer, --reviewer, --provider or --batch. Default, with no agent option: "
    "chosen from the API keys found (#10128).",
)
@click.option(
    "--ask-reviewer",
    default="",
    help="With --ask: another provider for the reviewer's sessions. Default: --ask's.",
)
@click.option(
    "--ask-mock-reviewer",
    "ask_mock",
    default="",
    help="With --ask: another provider for the mock review of each draft. Default: --ask's.",
)
@click.option(
    "--ask-session-proposer",
    "ask_session",
    is_flag=True,
    help="With --ask: propose in a Claude Code session, not with plain API calls (#10093).",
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
    "--priority-only",
    is_flag=True,
    help="Draw only units from the priority list. While every one is claimed, wait and draw "
    "again; never explore (#10581).",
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
    "heavy_lock.py). The loop keeps its model loaded, so it holds the lock until it ends. With "
    "OPENINTERPRETABILITY_HEAVY_LOCK=memory set, it keeps the cap by memory in place of the lock.",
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
@click.option(
    "--budget", type=click.FloatRange(0), default=None,
    help="Stop once this loop has spent USD or more, as `open-interpretability costs --usd` "
    "counts it (#3512). Checked between experiments. Not with --parallel.",
)  # fmt: skip
@click.option(
    "--daily-budget", type=click.FloatRange(0), default=None,
    help="Stop once all loops together have spent USD or more today (UTC), going by the "
    "ledgers and sessions in logs/loop/, as scripts/experiment-loop.sh does.",
)  # fmt: skip
def loop_command(
    proposer,
    reviewer,
    provider,
    judge_model,
    ask_provider,
    ask_reviewer,
    ask_mock,
    ask_session,
    resume_dir,
    max_experiments,
    epsilon,
    priority_only,
    corpus,
    worktree,
    one_heavy_job,
    max_failures,
    until_verified,
    max_turns,
    batch_size,
    batch_minutes,
    parallel,
    budget,
    daily_budget,
):
    """Run experiments back to back: draw, claim, audit, review, post and land each one.

    Each runs in a detached worktree reset to origin/main. A model loads once for the
    whole loop. Logs go to logs/loop/, one per experiment, and each prints a RESULT line.
    The loop honours `open-interpretability pause` and the stop file of scripts/experiment-loop.sh.
    When the installed packages change, the loop runs the same command again before its next draw.
    Each experiment's costs go to logs/loop/<stamp>.costs.jsonl, which --budget and
    --daily-budget add up.

    With no agent option, the loop chooses the --ask and --ask-reviewer providers from the
    API keys it finds. It prints the pair that it chose (docs/providers.md).

    \f
    Args:
        proposer: LiteLLM proposer model name, or empty string for provider default.
        reviewer: LiteLLM reviewer model name, or empty string for provider default.
        provider: Provider profile name from ``providers.toml``.
        judge_model: Optional judge model override.
        ask_provider: Provider name for headless ``ask`` sessions.
        ask_reviewer: Optional separate provider name for ``ask`` reviewer sessions.
        ask_mock: Optional separate provider name for the mock review.
        ask_session: If ``True``, propose in a Claude Code session.
        resume_dir: Exchange directory of a stopped ``--ask`` run to resume, or ``None``.
        max_experiments: Maximum experiments to run, or ``0`` for no limit.
        epsilon: Exploration probability for planner draws.
        priority_only: If ``True``, draw only priority units (``--priority-only``).
        corpus: Optional scan corpus file path.
        worktree: Detached git worktree path, or ``None`` for the default sibling directory.
        one_heavy_job: If ``True``, wait for the machine-wide heavy-job lock before loading.
        max_failures: Consecutive failure limit before stopping the loop.
        until_verified: Force until-verified retries on or off, or ``None`` for default chance.
        max_turns: Maximum turns for an until-verified draw.
        batch_size: Number of experiments to group into one PR, or ``0`` for one PR each.
        batch_minutes: Time limit in minutes before opening a batch PR, or ``0.0``.
        parallel: Number of parallel worker slots to run.
        budget: Dollars this loop may spend, or ``None`` for no cap.
        daily_budget: Dollars all loops may spend today (UTC), or ``None`` for no cap.

    Raises:
        click.UsageError: Two of the options can't go together.
        SystemExit: Always, when the loop ends, with its exit code.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--parallel", "2", "--budget", "5"]
        >>> CliRunner().invoke(loop_command, args).output.splitlines()[-1]
        "Error: --budget can't go with --parallel; use --daily-budget"
    """
    import sys

    from openinterpretability.loops.loop_budget import Budget
    from openinterpretability.planning.planner import plan_next

    if parallel > 1:
        if budget is not None:  # each slot is a process, so the cap would multiply (#3512)
            raise click.UsageError("--budget can't go with --parallel; use --daily-budget")
        if resume_dir is not None or worktree is not None or batch_size:
            raise click.UsageError("--parallel can't go with --resume, --worktree or --batch")
        raise SystemExit(explain_slots.run_slots(parallel, sys.argv, prefix="loop-run"))
    if resume_dir is not None:
        _resume_command(resume_dir, proposer, reviewer, provider, ask_provider, ask_reviewer,
                        batch_size, ask_mock, ask_session)  # fmt: skip
        return
    agents = (proposer, reviewer, provider, ask_provider, ask_reviewer, judge_model, batch_size)
    proposer, reviewer, asks = _resolve_agents(*agents, ask_mock, ask_session)
    shared = explain_slots.from_env()
    if shared is not None:
        worktree = worktree or explain_slots.slot_worktree()
        plan_next = _shared_draws(plan_next, shared, max_experiments)
        max_experiments = 0
    options = (max_experiments, epsilon, corpus, worktree, one_heavy_job, max_failures)
    batch = None
    if batch_size:
        from openinterpretability.loops.loop_batch import Batch

        batch = Batch(batch_size, batch_minutes)
    turns = {"until_verified": until_verified, "max_turns": max_turns}
    extra = {"judge": judge_model} if judge_model else {}
    extra |= {"priority_only": True} if priority_only else {}
    if budget is not None or daily_budget is not None:
        extra["budget"] = Budget(budget, daily_budget)
    raise SystemExit(
        run_loop(proposer, reviewer, plan_next, *options, **turns, batch=batch, asks=asks,
                 restart=True, **extra)
    )  # fmt: skip


def run_loop(  # long-function: one step per piece of the loop it sets up and tears down
    proposer, reviewer, plan_next, max_experiments=0, epsilon=0.7, corpus=None, worktree=None,
    one_heavy_job=False, max_failures=3, out=None, until_verified=False, max_turns=3,
    local=False, sessions=None, batch=None, judge=None, asks=None, priority_only=False,
    budget=None, restart=False,
) -> int:  # fmt: skip
    """Set up the loop's worktree, lock and runner cache, run it with ``plan_next``, and return.

    ``loop`` passes the planner's draw, and ``explain --run`` its targeted draws (#3744).
    The return value is the loop's exit code. ``out``, a dict, gets the loop as ``"loop"``,
    for its results and the reason it finished (#4474). ``until_verified`` is False by
    default, so a targeted run takes one turn per draw. ``loop`` passes its own (#4485).
    A ``local`` loop runs in the current checkout, and reads no PR claims: it makes no
    worktree, fetch, push or ``gh`` call (``explain --local``, #5827). ``sessions``
    (:class:`~openinterpretability.loops.loop_sessions.SessionRun`) runs each draw in a headless
    Claude Code session (#5831). ``batch`` (:class:`~openinterpretability.loops.loop_batch.Batch`)
    lands many experiments in one PR, and its last PR opens when the loop ends (#8213).
    ``judge`` overrides the judge model passed to ``verify`` (e.g., ``typesafe/jev-latest``).
    ``asks`` (:class:`~openinterpretability.loops.experiment_run.Asks`) has each agent answer in an
    ``ask`` session, with no driving session (#9215).

    Args:
        proposer: Proposer model name.
        reviewer: Reviewer model name.
        plan_next: Callable that draws the next unit to audit.
        max_experiments: Maximum experiments to run, or ``0`` for no limit.
        epsilon: Exploration probability passed to ``plan_next``.
        corpus: Optional scan corpus file path.
        worktree: Worktree path, or ``None`` for the default sibling directory.
        one_heavy_job: If ``True``, enable the machine-wide heavy-job lock.
        max_failures: Consecutive failure limit before stopping the loop.
        out: Optional dictionary that receives the ``Loop`` instance under ``"loop"``.
        until_verified: If ``True``, retry each draw until verified or ``max_turns``.
        max_turns: Maximum turns per until-verified draw.
        local: If ``True``, run in the current checkout without worktrees or PR claims.
        sessions: Optional ``SessionRun`` configuration for headless Claude Code sessions.
        batch: Optional ``Batch`` accumulator to land multiple experiments per PR.
        judge: Optional judge model name override.
        asks: Optional ``Asks`` configuration for ``ask`` sessions.
        priority_only: If ``True``, draw only priority units, and wait while all are claimed.
        budget: Optional :class:`~openinterpretability.loops.loop_budget.Budget`, the spending caps.
        restart: If ``True``, start the command again when the installed packages change
            (:mod:`~openinterpretability.loops.loop_restart`, #13535). Only ``loop`` sets it.

    Returns:
        The loop's exit code.
    """
    import time

    from openinterpretability import runner_cache
    from openinterpretability.loops.experiment_loop import Loop, Options
    from openinterpretability.loops.experiment_loop_helpers import loop_stop_marker
    from openinterpretability.planning.planner_claims import unit_claims

    repo, worktree = (Path.cwd(), Path.cwd()) if local else loop_worktree(worktree)
    held = None if local else hold_worktree(repo, worktree)  # one loop per worktree (#14996)
    corpus = corpus and str(Path(corpus).resolve())
    if reviewer == proposer:
        click.echo(
            f"warning: {proposer} both proposes and reviews, so reviews are "
            "self-reviewed; pass another --reviewer for independent ones.",
            err=True,
        )
    from openinterpretability.core.heavy_lock import ENABLE_ENV, memory_cap

    if one_heavy_job and not memory_cap():  # every load here, and in every child, takes the lock
        os.environ[ENABLE_ENV] = "1"
    runner_cache.keep()
    os.chdir(worktree)
    extra = {"judge": judge} if judge else {}
    options = Options(proposer, reviewer, epsilon, corpus, until_verified, max_turns,
                      local=local, sessions=sessions, batch=batch, asks=asks,
                      priority_only=priority_only, **extra)  # fmt: skip
    claims = (lambda: []) if local else unit_claims
    loop = Loop(options, repo / "logs" / "loop", max_experiments, max_failures, plan_next,
                claims, time.sleep)  # fmt: skip
    loop.budget = budget
    if not local:  # the marker that `scripts/experiment-loop.sh --stop` touches (#13536)
        loop.stop_marker = loop_stop_marker(worktree)
    if restart:
        loop.watch = loop_restart.Watch.for_worktree(worktree)
        loop.done = loop_restart.done_before()
    if out is not None:
        out["loop"] = loop
    try:
        try:
            code = loop.run()
        finally:
            if batch is not None:  # the last batch opens however the loop ends
                batch.flush(options.pending)
        loop_restart.restart_if_due(loop)  # after the batch flush, so no batch is lost
    finally:
        if held is not None:
            held.close()  # closing the file releases the lock; an exec closes it too
    return code


def hold_worktree(repo: Path, worktree: Path):
    """Lock ``worktree`` for this loop, or stop when another loop holds it (#14996).

    Two loops in one worktree check out their branches in the same folder. Then each
    session commits onto the other loop's branch. The lock is a ``flock`` on a file in
    the main repository's ``.git``, so ``git clean`` in the worktree does not remove it.
    The operating system releases it when the loop's process ends.

    Args:
        repo: The main repository (:func:`loop_worktree`).
        worktree: The loop's worktree.

    Returns:
        The open lock file. Keep it open while the loop runs, and close it after.

    Raises:
        click.ClickException: Another loop runs in ``worktree``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     held = hold_worktree(Path(tmp), Path(tmp) / "loop")
        ...     try:
        ...         hold_worktree(Path(tmp), Path(tmp) / "loop")
        ...     except click.ClickException as e:
        ...         print(e.message.startswith("another loop runs in"))
        ...     held.close()
        True
    """
    import fcntl
    import hashlib

    name = hashlib.sha256(str(worktree.resolve()).encode()).hexdigest()[:12]
    (repo / ".git").mkdir(parents=True, exist_ok=True)  # as loop_worktree makes it
    handle = open(repo / ".git" / f"oi-loop-{name}.lock", "w")  # noqa: SIM115  # held while it runs
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise click.ClickException(
            f"another loop runs in {worktree}: give this one its own with --worktree"
        ) from None
    return handle


def loop_worktree(worktree: Path | None = None) -> tuple[Path, Path]:
    """The main repository, and the loop's worktree beside it, made if missing.

    The repository is found from git's common directory, so the answer is the same from
    inside the worktree, as after ``explain --run`` (#4475).

    Args:
        worktree: Target worktree path, or ``None`` for ``<repo.parent>/<repo.name>-loop``.

    Returns:
        The main repository's folder, and the worktree's.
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
            from openinterpretability.loops.git_fetch import fetch_main_or_raise

            fetch_main_or_raise(click.ClickException, "git fetch failed")  # retried (#7533)
            # -f: git may still list a worktree whose folder was deleted, and then refuses the
            # path (#5965). It is a detached checkout, so -f takes no branch from elsewhere.
            _git("worktree", "add", "-f", "--detach", str(worktree), "origin/main")
        if (worktree / ".git").exists():
            from openinterpretability.checking.signing import configure_git_signing

            configure_git_signing(worktree)
    return repo, worktree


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
    land-experiment skill for when to use it (openinterpretability/loops/loop_bugs.py, issue #3261).

    \f
    Args:
        title: One-line summary of what failed.
        command_: Command that failed.
        error: Readable text stream containing the error output.
        branch: Git branch the loop ran on, or empty string.
        record: Record or slug associated with the experiment, or empty string.
        dry_run: If ``True``, print the report without posting to GitHub.

    Raises:
        click.ClickException: ``gh`` failed.

    Examples:
        >>> from click.testing import CliRunner
        >>> args = ["--title", "Crash", "--command", "pytest", "--dry-run"]
        >>> result = CliRunner().invoke(loop_bug_command, args, input="ValueError: bad")
        >>> result.output.splitlines()[0]
        'would post (fingerprint ...):'
    """
    from openinterpretability.loops.loop_bugs import Report, file

    report = Report(title, command_, error.read(), branch, record)
    try:
        click.echo(file(report, dry_run=dry_run))
    except subprocess.CalledProcessError as failed:
        raise click.ClickException(f"gh failed: {(failed.stderr or '').strip()[-300:]}") from None

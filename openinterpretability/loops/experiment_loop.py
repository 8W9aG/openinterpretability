"""``open-interpretability loop``: run experiments back to back with API agents (issue #3246).

Each iteration resets a detached worktree to ``origin/main`` and draws with the planner.
It claims the draw as ``choose-next-experiment`` does, then runs the draw's steps
(``draw_steps.steps``, the commands ``open-interpretability next --steps`` prints). Then it
posts the result, and lands it as the ``land-experiment`` skill does.
``open-interpretability`` commands run in this process, so a model loads once
(``runner_cache``). git and gh run as subprocesses.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.core.legacy_names import cache_base
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.records.evidence import forget_branches
from openinterpretability.loops.draw_steps import REVIEW_KINDS, VERBS, draw_slug, steps  # noqa: F401
from openinterpretability.loops.experiment_loop_helpers import (
    _CONSOLE,
    OOM_RETRIES,  # noqa: F401
    _loop_failed,
    _loop_one,
    _prune_experiment_branches,
    _variant,
    _verdict_of_record,
    _wait_while_paused,
    lock_released_on_failure,
    mark_ready,
    priority_draw,
    proposer_of,
    rest_unit,
    stop_asked,
)
from openinterpretability.loops.git_fetch import fetch_main_or_raise
from openinterpretability.loops.loop_commands import openinterpretability, sh  # noqa: F401
from openinterpretability.loops.loop_types import (  # noqa: F401  (re-exported)
    MERGE_PERMISSIONS,
    Finished,
    LoopError,
    Options,
    Result,
    merge_blockers,
)
from openinterpretability.loops.rate_limits import BACKOFF_MINUTES, is_rate_limit  # noqa: F401
from openinterpretability.planning.planner import claim_key
from openinterpretability.planning.planner_claims import lock_unclaimed
from openinterpretability.planning.until_verified import decide, keep_going, next_turn

OPENINTERPRETABILITY = ("uv", "run", "open-interpretability")


AGENT_ONLY_KINDS = ("circuit",)  # draws that need an agent to write a file, without a prompt
NO_PRIORITY = "no priority unit was free for an hour; the list may be done (#10581)"
AGENT_ONLY_REDRAWS = 5  # draws before the loop gives up on finding one it can run
NO_PR = "no pull requests found"  # gh's error when GitHub shows no PR for the branch
PR_WAITS = (1, 2, 4, 8, 16)  # seconds between the reads of a new PR's URL (#15044)


def run_command(command: str) -> None:
    """Run one step's command: ``uv run open-interpretability …`` in-process, others in a shell.

    Args:
        command: Shell command string to run in-process or as a subprocess.

    Examples:
        >>> run_command("echo hi")
        $ echo hi
        hi
    """
    args = shlex.split(command)
    if tuple(args[:3]) == OPENINTERPRETABILITY:
        openinterpretability(args[3:])
    else:
        sh(args)


def reset() -> None:
    """Detach the current worktree at a fresh ``origin/main`` and drop old experiment branches.

    A branch that another worktree has checked out stays, since git refuses to delete it
    (#6039). It belongs to another session, or to a stale worktree that its owner prunes.
    """
    from openinterpretability.loops.loop_restart import check_code

    fetch_main_or_raise(LoopError, "`git fetch origin` failed")  # retried on a ref lock (#7533)
    forget_branches()  # this draw finds the blobs pushed since the last one (#12273)
    sh(["git", "checkout", "--quiet", "--force", "--detach", "origin/main"])
    sh(["git", "clean", "-fdq"])
    _prune_experiment_branches(sh)
    check_code()  # restart before drawing when origin/main updated code (#15144)


def draw(options: Options, plan_next, claims, lock=None):
    """Draw with the planner, which passes over each draw that this loop can't run.

    These are the reviews of the reviewer's own proposals, and the kinds that need an agent.
    The planner gets the check as ``runnable``, so it applies it before it locks a unit
    (#16315). A draw of a planner that ignores ``runnable`` is checked here, and drawn again.

    ``plan_next`` and ``claims`` are passed in so that tests can replace them.

    Args:
        options: Loop options supplying ``epsilon``, ``reviewer``, and skip settings.
        plan_next: Planner callable that returns the next draw.
        claims: Callable returning active claims to avoid duplicate draws.
        lock: Optional lock callback forwarded to ``plan_next``.

    Returns:
        The planner's draw.

    Raises:
        LoopError: No draw in :data:`AGENT_ONLY_REDRAWS` tries can run here.

    Examples:
        >>> from types import SimpleNamespace
        >>> plan = SimpleNamespace(choice=SimpleNamespace(kind="explore"))
        >>> draw(Options("a/p", "b/r"), lambda wiki, **kwargs: plan, claims=dict) is plan
        True
    """
    from openinterpretability.loops.experiment_run import skipped_kinds

    skipped = skipped_kinds(options, AGENT_ONLY_KINDS)  # --ask skips more kinds (#9215)

    def runnable(c) -> bool:
        """Tell if this loop can run a candidate.

        Args:
            c: The planner's candidate.
        """
        # A circuit draw with a prompt has a task writer. One without has none (#4286, #4488).
        if c.kind in skipped and c.prompt is None:
            return False
        return c.kind not in REVIEW_KINDS or proposer_of(c.record) != options.reviewer

    refused = []
    for _ in range(AGENT_ONLY_REDRAWS):
        plan = plan_next(DEFAULT_WIKI_DIR, epsilon=options.epsilon, claims=claims(), lock=lock,
                         runnable=runnable)  # fmt: skip
        if runnable(plan.choice):
            return plan
        refused.append(f"{plan.choice.kind} {plan.choice.slug}")
    raise LoopError(
        f"no draw that {options.reviewer} can run, in {AGENT_ONLY_REDRAWS} tries: it needs an "
        f"agent, or {options.reviewer} proposed the record ({', '.join(refused)})"
    )


def pr_url() -> str:
    """The URL of the pull request for the branch that is checked out.

    GitHub can take a moment to show a new PR by its branch, so ``gh pr view`` can fail just
    after ``gh pr create``. This reads again after each of :data:`PR_WAITS` (#15044). The
    error goes up to the caller after the last wait, and at once when it is another failure.

    Returns:
        The URL.
    """
    view = ["gh", "pr", "view", "--json", "url", "-q", ".url"]
    for seconds in PR_WAITS:
        try:
            return sh(view)
        except LoopError as exc:
            if NO_PR not in str(exc):
                raise
        time.sleep(seconds)
    return sh(view)


def new_files(prefix: Path) -> list[Path]:
    """Files under ``prefix`` that git does not track yet.

    Args:
        prefix: Directory path under which to list untracked git files.

    Returns:
        The files' paths.
    """
    out = sh(["git", "ls-files", "--others", "--exclude-standard", str(prefix)])
    return [Path(line) for line in out.splitlines() if line]


def verdict_of(kind: str, key: str, new=None) -> tuple[str, str]:
    """The new record's verdict and the commit message that posts it.

    A scan that stopped on its unit writes a draw or stop record and no experiment, so
    its verdict is STOPPED. ``new`` gives the new files under a folder: by default
    :func:`new_files`, which asks git. A local run passes its own (#5827).

    Args:
        kind: Draw kind determining which record directory to inspect.
        key: Claim key for formatting the commit message.
        new: Optional callable replacing :func:`new_files` in local runs.

    Returns:
        ``(verdict, commit message)``.
    """
    return _verdict_of_record(kind, key, new or new_files)


def post(kind: str, key: str, ready: bool = True) -> str:
    """Write the pages, check, commit ``wiki/``, push it and its evidence, and mark it ready.

    Args:
        kind: Draw kind for record commit formatting.
        key: Claim key for record commit formatting.
        ready: Mark the PR ready. An until-verified draw does it once, after its last turn,
            so that the PR can't merge while a later turn runs (#9892).

    Returns:
        The new record's verdict.
    """
    from openinterpretability.loops.loop_batch import commit_records

    openinterpretability(["wiki"])
    openinterpretability(["check", "--base-ref", "origin/main"])
    status = commit_records(kind, key, evidence=True)  # CI needs a slim record's blobs (#8213)
    if ready:
        mark_ready()
    return status


def say(text: str) -> None:
    """Print one progress line of the iteration, at once (#3142).

    Every stage prints one, so a slow iteration doesn't look like a stuck one. The line
    goes to the iteration's log and to the console that runs the loop. The ``RESULT``
    line at the end is separate, and its form is unchanged.

    Args:
        text: Progress message to print to stdout and active console streams.

    Examples:
        >>> from openinterpretability.explain.running.explain_slots import SLOT_ENV
        >>> getfixture("monkeypatch").delenv(SLOT_ENV, raising=False)
        >>> say("posting the result")
        loop: posting the result
    """
    from openinterpretability.explain.running.explain_slots import SLOT_ENV

    slot = os.environ.get(SLOT_ENV)  # a slot of explain --run --parallel N (#7389)
    line = f"loop[{slot}]: {text}" if slot else f"loop: {text}"
    print(line, flush=True)
    for console in _CONSOLE:
        if console is not sys.stdout:
            print(line, file=console, flush=True)


def land(url: str) -> bool:
    """Hand the PR over to whoever merges it, without waiting for CI (#5826). True if merged.

    The loop never waits for the checks and never merges. ``auto-merge.yml`` merges a PR
    that it qualifies once CI passes, and a maintainer takes any other. A PR that is still
    a draft is marked ready, so the workflow sees it.

    Args:
        url: Pull request URL to mark ready and evaluate for auto-merge.

    Returns:
        Whether the PR is merged already.
    """
    view = json.loads(sh(["gh", "pr", "view", url, "--json", "state,isDraft,files"]))
    if view.get("state") == "MERGED":  # the auto-merge workflow got there first
        return True
    if view.get("isDraft"):
        mark_ready(url)
    permission = sh(["gh", "repo", "view", "--json", "viewerPermission", "-q", ".viewerPermission"])
    if reasons := merge_blockers(view, permission):
        sh(["gh", "pr", "comment", url, "--body",
            "Left for a maintainer: " + "; ".join(reasons) + "."])  # fmt: skip
        say("left for a maintainer: " + "; ".join(reasons))
    else:
        say("left for auto-merge, once CI passes")
    return False


def delete_branch() -> None:
    """Delete the checked-out branch on origin, so that a later draw can claim it again."""
    branch = sh(["git", "rev-parse", "--abbrev-ref", "HEAD"])
    sh(["git", "push", "--quiet", "origin", "--delete", branch], check=False)


def iteration(options: Options, plan_next, claims) -> Result:
    """Run one experiment: reset, draw, claim, run, post and land, or a local one (#5827).

    It raises :class:`Finished` when a stop file ends the wait for a priority unit.

    Args:
        options: Loop configuration selecting standard, local, session, or batch execution.
        plan_next: Planner callable that selects the next draw.
        claims: Callable returning active claims.

    Returns:
        The outcome.

    Raises:
        LoopError: The draw can't run.
    """
    if (variant := _variant(options)) is not None:
        return variant(options, plan_next, claims)

    def once():  # each draw, also a redraw while it waits, reads a fresh main (#11631)
        reset()
        with options.pending.applied():  # the open PRs' records count too (#5826)
            return draw(options, plan_next, claims, lock=lock_unclaimed)  # (#8703)

    stopped = stop_file().exists
    plan = priority_draw(once, time.sleep, say, stopped) if options.priority_only else once()
    if plan is None:
        raise Finished(f"{stop_file()} exists") if stopped() else LoopError(NO_PRIORITY)
    slug = draw_slug(plan.choice)
    if slug is None:
        raise LoopError(f"the unit of a {plan.choice.kind} draw on {plan.choice.model} is unknown")
    from openinterpretability.loops.experiment_run import draw_work  # the steps and runner (#9215)

    with lock_released_on_failure(plan.choice, claim_key(slug)):
        (claim, *work, _), run = draw_work(options, plan)
        say(f"drew {plan.choice.kind} {slug} on {plan.choice.model}")
        for command in claim.commands:
            run_command(command)
    url = pr_url()
    say(f"claimed: {url}")
    more = decide(plan.seed, options.until_verified)
    try:
        status = run_work(work, plan.choice.kind, claim_key(slug), run, ready=not more)
    except Exception as exc:  # nothing was posted, so the claim goes
        note = f"Abandoned by `open-interpretability loop`: {exc}"
        sh(["gh", "pr", "close", url, "--comment", note], check=False)
        delete_branch()
        rest_unit(claim_key(slug), exc)  # the next draws take other units (#12273)
        raise
    if more:
        status = more_turns(options, plan.choice.kind, slug, status, url)
    merged = land(url)  # marks the draft ready: once, after the last turn (#9892)
    options.pending.keep()
    return Result(slug, status, url, merged)


def more_turns(options: Options, kind: str, slug: str, status: str, url=None) -> str:
    """Run an until-verified draw's later turns on its branch (#4485); return the last verdict.

    Each turn is the unit's superseding follow-up, which builds on the turn before. The
    sequence ends on a terminal verdict, on a unit with no such follow-up, or after
    ``options.max_turns``. The PR lands once, after the last turn.

    Args:
        options: Loop configuration supplying ``max_turns`` and runner settings.
        kind: Draw kind from the most recent turn.
        slug: Unit slug iterated across turns.
        status: Verdict status from the most recent turn.
        url: The draw's PR. With it, a turn that fails ends the draw: the PR gets a comment and
            the last posted verdict is returned, so the turns that posted land (#9892).

    Returns:
        The last verdict that was posted.
    """
    turn = 1
    try:
        while keep_going(kind, status, turn, options.max_turns):
            plan = next_turn(slug, DEFAULT_WIKI_DIR)
            if plan is None:
                say(f"no superseding follow-up for {slug}: the draw ends at turn {turn}")
                break
            turn, kind = turn + 1, plan.choice.kind
            say(f"turn {turn}/{options.max_turns}: {kind} after {status}")
            from openinterpretability.loops.experiment_run import draw_work

            (_, *work, _), run = draw_work(options, plan)
            status = run_work(work, kind, claim_key(slug), run, ready=False)
    except Exception as exc:  # status is still the verdict of the last turn that posted
        if url is None:
            raise
        note = f"A later turn of this until-verified draw failed, so it ends here: {exc}"
        sh(["gh", "pr", "comment", url, "--body", note], check=False)
        say(f"a later turn failed, so the turns that posted land: {exc}")
    return status


def run_steps(work, run=None) -> None:
    """Run every step after the claim. A scan that stops on its unit ends the steps there.

    Args:
        work: The draw's steps, from its first work step to its last.
        run: An :class:`.experiment_run.Runner`, or None to run each command as it is (Plain).

    Examples:
        >>> run_steps([])  # a draw with no work step
    """
    from openinterpretability.loops.experiment_run import Plain
    from openinterpretability.scans.evidence import Unauditable

    run = run or Plain()
    if hasattr(run, "start"):
        run.start(work)
    try:
        for i, step in enumerate(work, 1):
            say(f"step {i}/{len(work)}: {step.title}")
            run.run(step)
    except Unauditable as exc:
        sys.stdout.write(f"The scan stopped on the unit: {exc}\n")


def run_work(work, kind: str, key: str, run=None, ready: bool = True) -> str:
    """Run every step after the claim, then post. A scan that stops on its unit posts at once.

    Args:
        work: Draw steps after the claim step.
        kind: Draw kind forwarded to :func:`post`.
        key: Claim key forwarded to :func:`post`.
        run: Optional :class:`.experiment_run.Runner` that executes each step.
        ready: Mark the PR ready after posting (:func:`post`).

    Returns:
        The new record's verdict.
    """
    run_steps(work, run)
    say("posting the result")
    return post(kind, key, ready)


def stop_file() -> Path:
    """The kill switch that ``scripts/experiment-loop.sh`` also honours.

    Returns:
        The file's path. The loop stops when it exists.

    Examples:
        >>> getfixture("monkeypatch").setenv("OPENINTERPRETABILITY_STOP_FILE", "stop-here")
        >>> stop_file().name
        'stop-here'
    """
    return Path(os.environ.get("OPENINTERPRETABILITY_STOP_FILE") or cache_base() / "stop")


@dataclass
class Loop:
    """The loop's counters, and the pieces that tests replace."""

    options: Options
    log_dir: Path
    max_experiments: int = 0  # 0: until stopped
    max_failures: int = 3
    plan_next: object = None
    claims: object = None
    sleep: object = None
    done: int = 0
    failures: int = 0
    backoffs: int = 0
    results: list = field(default_factory=list)  # each iteration's Result, for the caller
    finished: str | None = None  # why the draws ended, when they did (Finished)
    budget: object = None  # loop_budget.Budget: the spending caps, or None for none (#3512)
    ledgers: list = field(default_factory=list)  # each iteration's costs ledger (#3512)
    stop_marker: Path | None = None  # this loop's STOP_MARKER, or None for none (#13536)

    def run(self) -> int:
        """Run until the limit, a stop file, a budget or too many failures; return the code.

        Returns:
            The exit code: 0 for a planned stop.

        Examples:
            >>> logs = getfixture("tmp_path")
            >>> loop = Loop(Options("a/p", "b/r"), logs, max_experiments=1, done=1)
            >>> loop.run()  # its one experiment is done
            0
        """
        while not self.max_experiments or self.done < self.max_experiments:
            if stop_asked(self.stop_marker):
                return 0
            if self.budget is not None and (why := self.budget.reason(self.ledgers, self.log_dir)):
                print(f"Stopping: {why}.", flush=True)  # pragma: no mutate, equivalent
                return 0
            self._wait_while_paused()
            if (code := self._one()) is not None:
                return code
        return 0

    def _one(self) -> int | None:
        """Run one iteration and count it. Return an exit code when the loop must stop."""
        return _loop_one(self)

    def _failed(self, exc: Exception, log: Path) -> int | None:
        """Back off on a rate limit, count any other failure, and say when to stop.

        Args:
            exc: Exception raised by the failed iteration.
            log: Path to the iteration's log file.
        """
        return _loop_failed(self, exc, log)

    def _wait_while_paused(self) -> None:
        """Wait, a minute at a time, while ``open-interpretability pause`` is in force."""
        _wait_while_paused(self)

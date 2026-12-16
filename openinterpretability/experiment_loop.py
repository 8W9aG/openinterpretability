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
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from openinterpretability.core.evidence import forget_branches
from openinterpretability.core.legacy_names import cache_base
from openinterpretability.core.paths import DEFAULT_WIKI_DIR
from openinterpretability.core.record_kinds import reproducible
from openinterpretability.draw_steps import REVIEW_KINDS, VERBS, draw_slug, steps  # noqa: F401
from openinterpretability.experiment_loop_helpers import (
    _CONSOLE,
    OOM_RETRIES,  # noqa: F401
    _loop_failed,
    _loop_one,
    _prune_experiment_branches,
    _run_cli_with_oom_retry,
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
from openinterpretability.git_fetch import fetch_main_or_raise
from openinterpretability.loop_pending import PendingRecords
from openinterpretability.planner import claim_key
from openinterpretability.planner_claims import lock_unclaimed
from openinterpretability.push_retry import retried
from openinterpretability.rate_limits import BACKOFF_MINUTES, is_rate_limit  # noqa: F401
from openinterpretability.until_verified import decide, keep_going, next_turn

MERGE_PERMISSIONS = ("ADMIN", "MAINTAIN", "WRITE")
OPENINTERPRETABILITY = ("uv", "run", "open-interpretability")


class LoopError(Exception):
    """One iteration failed. Its message is the reason that the loop gives."""


AGENT_ONLY_KINDS = ("circuit",)  # draws whose steps need an agent to write a file
NO_PRIORITY = "no priority unit was free for an hour; the list may be done (#10581)"
AGENT_ONLY_REDRAWS = 5  # draws before the loop gives up on finding one it can run


class Finished(Exception):
    """The draws have nothing left to run: the loop ends cleanly. The message says why."""


@dataclass(frozen=True)
class Options:
    """What every iteration of a loop shares."""

    proposer: str
    reviewer: str
    epsilon: float = 0.7
    corpus: str | None = None  # None: each new scan uses the model's shared weekly corpus
    until_verified: bool | None = False  # None: a seeded chance per draw (until_verified.py)
    max_turns: int = 3  # an until-verified draw's turns, at most (until_verified.MAX_TURNS)
    pending: PendingRecords = field(default_factory=PendingRecords)  # open PR records (#5826)
    local: bool = False  # explain --local: run in checkout with no PR (#5827)
    sessions: object = None  # loop_sessions.SessionRun for headless Claude sessions (#5831)
    batch: object = None  # loop --batch: a loop_batch.Batch, one PR for many experiments (#8213)
    judge: str | None = None  # optional --judge-model override (e.g., typesafe/jev-latest, #8212)
    asks: object = None  # loop --ask: an experiment_run.Asks, agents with no driver (#9215)
    priority_only: bool = False  # loop --priority-only: never explore (#10581)


@dataclass(frozen=True)
class Result:
    """The outcome of one iteration, as the RESULT line reports it."""

    slug: str | None
    verdict: str
    url: str | None = None
    merged: bool = False
    record: str | None = None  # a local run's record, relative to the checkout (#5827)

    def line(self) -> str:
        """``RESULT: <slug> <verdict> <PR url> <merged|open>``, or ``RESULT: none <why>``.

        A local run's line is ``RESULT: <slug> <verdict> local <record>``.
        """
        if self.slug is None:
            return f"RESULT: none {self.verdict}"
        if self.record is not None:
            return f"RESULT: {self.slug} {self.verdict} local {self.record}"
        return (
            f"RESULT: {self.slug} {self.verdict} {self.url} {'merged' if self.merged else 'open'}"
        )


def sh(args: list[str], check: bool = True, timeout: float | None = None) -> str:
    """Run ``args`` in the current directory and return its stdout; echo both streams.

    Args:
        args: Command and arguments to execute.
        check: When True, raise :class:`LoopError` on a non-zero exit code.
        timeout: Optional timeout in seconds before raising :class:`LoopError`.
    """
    try:
        done = retried(
            args, lambda: subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        )
    except subprocess.TimeoutExpired as exc:
        raise LoopError(f"`{' '.join(args[:3])}` timed out") from exc
    sys.stdout.write(f"$ {shlex.join(args)}\n{done.stdout}{done.stderr}")
    if check and done.returncode != 0:
        tail = (done.stderr or done.stdout).strip().splitlines()[-1:] or ["no output"]
        raise LoopError(f"`{' '.join(args[:3])}` failed: {tail[0]}")
    return done.stdout.strip()


def openinterpretability(args: list[str]) -> None:
    """Run one ``open-interpretability`` command, or forward a model step to the worker (#9224).

    A non-zero exit raises LoopError. A retryable CUDA out-of-memory error clears GPU caches
    and retries with smaller batches (#13485).

    Args:
        args: CLI arguments after ``open-interpretability``.
    """
    from openinterpretability.cli import cli
    from openinterpretability.model_worker import FORWARDED, WORKER_ENV, command_of, forward

    sys.stdout.write(f"$ openinterpretability {shlex.join(args)}\n")
    path = os.environ.get(WORKER_ENV)
    if path and command_of(args) in FORWARDED and (code := forward(path, args)) is not None:
        if code != 0:
            raise LoopError(f"`openinterpretability {args[0]}` exited {code}")
        return
    _run_cli_with_oom_retry(cli, args)


def run_command(command: str) -> None:
    """Run one step's command: ``uv run open-interpretability …`` in-process, others in a shell.

    Args:
        command: Shell command string to run in-process or as a subprocess.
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
    fetch_main_or_raise(LoopError, "`git fetch origin` failed")  # retried on a ref lock (#7533)
    forget_branches()  # this draw finds the blobs pushed since the last one (#12273)
    sh(["git", "checkout", "--quiet", "--force", "--detach", "origin/main"])
    sh(["git", "clean", "-fdq"])
    _prune_experiment_branches(sh)


def draw(options: Options, plan_next, claims, lock=None):
    """Draw with the planner. A review the reviewer can't do independently is drawn again once.

    ``plan_next`` and ``claims`` are passed in so that tests can replace them.

    Args:
        options: Loop options supplying ``epsilon``, ``reviewer``, and skip settings.
        plan_next: Planner callable that returns the next draw.
        claims: Callable returning active claims to avoid duplicate draws.
        lock: Optional lock callback forwarded to ``plan_next``.
    """
    from openinterpretability.experiment_run import skipped_kinds

    for _ in range(AGENT_ONLY_REDRAWS):
        plan = plan_next(DEFAULT_WIKI_DIR, epsilon=options.epsilon, claims=claims(), lock=lock)
        c = plan.choice
        if c.kind in skipped_kinds(options, AGENT_ONLY_KINDS):  # --ask skips more (#9215)
            continue  # its task is written by an agent, which this loop doesn't have (#4286)
        if c.kind not in REVIEW_KINDS or proposer_of(c.record) != options.reviewer:
            return plan
    raise LoopError(f"no draw that {options.reviewer} can run, in {AGENT_ONLY_REDRAWS} tries")


def pr_url() -> str:
    """The URL of the pull request for the branch that is checked out."""
    return sh(["gh", "pr", "view", "--json", "url", "-q", ".url"])


def new_files(prefix: Path) -> list[Path]:
    """Files under ``prefix`` that git does not track yet.

    Args:
        prefix: Directory path under which to list untracked git files.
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
    """
    return _verdict_of_record(kind, key, new or new_files)


def post(kind: str, key: str, ready: bool = True) -> str:
    """Write the pages, check, commit ``wiki/``, push it and its evidence, and mark it ready.

    Args:
        kind: Draw kind for record commit formatting.
        key: Claim key for record commit formatting.
        ready: Mark the PR ready. An until-verified draw does it once, after its last turn,
            so that the PR can't merge while a later turn runs (#9892).
    """
    from openinterpretability.loop_batch import commit_records

    openinterpretability(["wiki"])
    openinterpretability(["check", "--base-ref", "origin/main"])
    status = commit_records(kind, key, evidence=True)  # CI needs a slim record's blobs (#8213)
    if ready:
        mark_ready()
    return status


def merge_blockers(view: dict, permission: str) -> list[str]:
    """Why the auto-merge workflow won't merge the PR described by ``view``, if at all.

    ``view`` is ``gh pr view --json files``. The rules are ``auto-merge.yml``'s: the
    maintainer's PR may change anything in ``wiki/``, and anyone else's only records that CI
    reproduces. A token below ``WRITE`` means that CI waits for a maintainer's approval.

    Args:
        view: Parsed ``gh pr view --json files`` payload for the PR.
        permission: GitHub repository permission level for the current token.
    """
    files = [f["path"] for f in view.get("files", [])]
    wiki = f"{DEFAULT_WIKI_DIR}/"
    reasons = [f"it changes {p}, outside {wiki}" for p in files if not p.startswith(wiki)]
    if permission != "ADMIN":  # anyone but the maintainer: reproducible records only (#4792)
        reasons += [f"{p} is not a record that CI reproduces" for p in files
                    if p.startswith(wiki) and not reproducible(p)]  # fmt: skip
    if permission not in MERGE_PERMISSIONS:
        reasons.append(f"CI needs a maintainer's approval (the token's permission is "
                       f"{permission or 'unknown'})")  # fmt: skip
    return reasons


def say(text: str) -> None:
    """Print one progress line of the iteration, at once (#3142).

    Every stage prints one, so a slow iteration doesn't look like a stuck one. The line
    goes to the iteration's log and to the console that runs the loop. The ``RESULT``
    line at the end is separate, and its form is unchanged.

    Args:
        text: Progress message to print to stdout and active console streams.
    """
    from openinterpretability.explain_slots import SLOT_ENV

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

    Args:
        options: Loop configuration selecting standard, local, session, or batch execution.
        plan_next: Planner callable that selects the next draw.
        claims: Callable returning active claims.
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
    from openinterpretability.experiment_run import draw_work  # the steps and runner (#9215)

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
            from openinterpretability.experiment_run import draw_work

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
    """
    from openinterpretability.evidence import Unauditable
    from openinterpretability.experiment_run import Plain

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
    """
    run_steps(work, run)
    say("posting the result")
    return post(kind, key, ready)


def stop_file() -> Path:
    """The kill switch that ``scripts/experiment-loop.sh`` also honours."""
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
    watch: object = None  # loop_restart.Watch: start again when the packages change (#13535)

    def run(self) -> int:
        """Run until the limit, a stop file, a budget or too many failures; return the code."""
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

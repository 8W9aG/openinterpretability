"""Private loop helpers for :mod:`.experiment_loop`."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openinterpretability.loops.experiment_loop import Options

_CONSOLE: list = []  # the loop's own stdout, while an iteration writes to its log


def _variant(options: Options):
    """The iteration of a local run (#5827), a run in sessions (#5831) or a batch (#8213), or None.

    Args:
        options: The loop's options.
    """
    if options.local:
        from openinterpretability.loops.loop_local import local_iteration

        return local_iteration
    if options.sessions is not None:
        from openinterpretability.loops.loop_sessions import session_iteration

        return session_iteration
    if options.batch is not None:
        from openinterpretability.loops.loop_batch import batch_iteration

        return batch_iteration
    return None


def _prune_experiment_branches(sh_fn) -> None:
    """Delete local experiment branches not checked out in any worktree.

    Args:
        sh_fn: Shell runner callable taking an argument list.
    """
    worktrees = sh_fn(["git", "worktree", "list", "--porcelain"])
    taken = {
        line.removeprefix("branch refs/heads/")
        for line in worktrees.splitlines()
        if line.startswith("branch refs/heads/")
    }
    branches = sh_fn(["git", "for-each-ref", "--format=%(refname:short)", "refs/heads/experiment/"])
    for branch in branches.split():
        if branch not in taken:
            sh_fn(["git", "branch", "-D", branch])


def _verdict_of_record(kind: str, key: str, files) -> tuple[str, str]:
    """Read the new record for ``kind`` and format its verdict and commit message.

    Args:
        kind: Draw kind determining which record directory to inspect.
        key: Claim key for formatting the commit message.
        files: Callable returning untracked or newly written files under a directory.
    """
    from openinterpretability.core.paths import (
        DEFAULT_WIKI_DIR,
        draws_dir,
        experiments_dir,
        stops_dir,
    )
    from openinterpretability.core.records.explanation_records import EXPLANATIONS_WIKI
    from openinterpretability.core.schemas import AuditRecord
    from openinterpretability.loops import experiment_loop

    if kind == "circuit":  # a circuit draw writes a record (core/records/circuit_records.py)
        from openinterpretability.core.records.circuit_records import CIRCUITS_WIKI, CircuitRecord

        found = [p for p in files(DEFAULT_WIKI_DIR / CIRCUITS_WIKI) if p.suffix == ".json"]
        if not found:
            raise experiment_loop.LoopError("the draw's steps wrote no circuit record")
        status = CircuitRecord.model_validate_json(Path(found[0]).read_text()).verdict.status
        return status, f"{experiment_loop.VERBS[kind]} {key} ({status})"
    if kind == "explanation":  # an explanation draw writes an explanation record, no verdict
        if not files(DEFAULT_WIKI_DIR / EXPLANATIONS_WIKI):
            raise experiment_loop.LoopError("the draw's steps wrote no explanation")
        return "EXPLAINED", f"{experiment_loop.VERBS[kind]} {key}"
    records = [p for p in files(experiments_dir(DEFAULT_WIKI_DIR)) if p.suffix == ".json"]
    if not records:
        if files(draws_dir(DEFAULT_WIKI_DIR)) or files(stops_dir(DEFAULT_WIKI_DIR)):
            return "STOPPED", f"{experiment_loop.VERBS[kind]} {key} (STOPPED)"
        raise experiment_loop.LoopError("the draw's steps wrote no record")
    verdict = AuditRecord.model_validate_json(records[0].read_text()).verdict
    accuracy = verdict.metrics.balanced_accuracy if verdict.metrics else None
    shown = "n/a" if accuracy is None else f"{accuracy:.2f}"
    return verdict.status, f"{experiment_loop.VERBS[kind]} {key} ({verdict.status}, {shown})"


def _loop_one(loop) -> int | None:
    """Run one iteration and count it. Return an exit code when the loop must stop.

    Args:
        loop: Active ``Loop`` instance running the experiment loop.
    """
    watch = getattr(loop, "watch", None)
    if watch is not None and watch.due():  # before any claim
        return 0
    from datetime import UTC, datetime

    from openinterpretability.loops import experiment_loop, loop_restart
    from openinterpretability.loops.loop_budget import costs_ledger, ledger_path

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    loop.log_dir.mkdir(parents=True, exist_ok=True)
    log = loop.log_dir / f"{stamp}.log"
    ledger = ledger_path(log)  # what this iteration spends, for the budgets (#3512)
    if ledger not in loop.ledgers:  # two iterations in one second share a stamp
        loop.ledgers.append(ledger)
    _CONSOLE[:] = [sys.stdout]
    try:
        with (
            open(log, "w") as out,
            redirect_stdout(out),
            redirect_stderr(out),
            costs_ledger(ledger),
            loop_restart.watching(watch),
        ):
            result = experiment_loop.iteration(loop.options, loop.plan_next, loop.claims)
    except loop_restart.RestartNeeded as exc:  # origin/main updated code before draw (#15144)
        print(f"Restarting: {exc}.", flush=True)
        return 0
    except experiment_loop.Finished as exc:  # a targeted run (explain --run) has no target left
        loop.finished = str(exc)
        print(f"RESULT: none finished: {exc}", flush=True)
        return 0
    except Exception as exc:  # any failure of one experiment; the loop decides what next
        return loop._failed(exc, log)
    finally:
        _CONSOLE.clear()
    loop.done, loop.failures, loop.backoffs = loop.done + 1, 0, 0
    loop.results.append(result)
    print(result.line(), flush=True)
    return None


STALE_CODE = "main's records need newer code: start the loop again from a fresh main"


def _loop_failed(loop, exc: Exception, log: Path) -> int | None:
    """Back off on a rate limit, count any other failure, and say when to stop.

    Args:
        loop: Active ``Loop`` instance handling a failed iteration.
        exc: Exception raised by the failed iteration.
        log: Path to the iteration's log file.
    """
    from openinterpretability.loops import experiment_loop

    if (slug := getattr(exc, "nothing_ran", None)) and hasattr(loop.plan_next, "unstart"):
        loop.plan_next.unstart(slug)  # a session that ran nothing uses no attempt (#6066)
    from openinterpretability.loops.rate_limits import (
        NETWORK_BACKOFF_MINUTES,
        is_network_error,
        needs_newer_code,
    )

    if needs_newer_code(exc):  # every draw would fail the same way, so stop now (#12374)
        print(f"RESULT: none {STALE_CODE} ({log})", flush=True)
        return 1
    if experiment_loop.is_rate_limit(exc):
        return _back_off(loop, experiment_loop.BACKOFF_MINUTES, "rate limited", log)
    if is_network_error(exc):  # an outage is no failed experiment (#11895)
        return _back_off(loop, NETWORK_BACKOFF_MINUTES, "no network", log)
    loop.failures += 1
    print(f"RESULT: none {exc} ({log})", flush=True)
    return 1 if loop.failures >= loop.max_failures else None


def _back_off(loop, backoff, why: str, log: Path) -> int | None:
    """Wait the next of the ``backoff`` minutes, or return 1 when every wait is used.

    Args:
        loop: Active ``Loop`` instance; its ``backoffs`` counts the waits so far.
        backoff: The minutes of each wait, in order.
        why: What the loop waits for, such as "rate limited".
        log: Path to the iteration's log file.

    Returns:
        None when the loop goes on after the wait, or 1 when every wait is used.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> loop = N(backoffs=0, sleep=lambda s: None)
        >>> _back_off(loop, (1,), "no network", Path("x.log")), loop.backoffs
        No network; waiting 1 min (x.log)
        (None, 1)
        >>> _back_off(loop, (1,), "no network", Path("x.log"))
        RESULT: none no network after 1 waits (x.log)
        1
    """
    if loop.backoffs == len(backoff):
        print(f"RESULT: none {why} after {loop.backoffs} waits ({log})")
        return 1
    minutes = backoff[loop.backoffs]
    loop.backoffs += 1
    print(f"{why.capitalize()}; waiting {minutes} min ({log})", flush=True)
    loop.sleep(minutes * 60)
    return None


def _wait_while_paused(loop) -> None:
    """Wait, a minute at a time, while ``open-interpretability pause`` is in force.

    Args:
        loop: Active ``Loop`` instance waiting while paused.
    """
    from openinterpretability.core import pause
    from openinterpretability.loops import experiment_loop

    say_once = print
    while (paused := pause.read()) is not None and not experiment_loop.stop_file().exists():
        if say_once is not None:
            say_once(paused.describe(), flush=True)
            say_once = None
        loop.sleep(60)


# The name of one loop's stop marker in its worktree's git folder. `scripts/experiment-loop.sh
# --stop` touches it (own_stop_marker), and the loop removes it as it stops (#13536).
STOP_MARKER = "loop-stop"


def stop_asked(marker: Path | None) -> bool:
    """Say why the loop stops and return True, when a stop file or the loop's marker exists.

    The global stop file stops every loop, and it stays. The loop's own stop marker stops
    this loop only, and this function removes it.

    Args:
        marker: This loop's :data:`STOP_MARKER` path, or ``None`` when the loop has none.

    Returns:
        True when the loop must stop now, else False.

    >>> import os, tempfile
    >>> from unittest import mock
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     marker, stop = Path(tmp) / STOP_MARKER, str(Path(tmp) / "stop")
    ...     marker.touch()
    ...     with mock.patch.dict(os.environ, {"OPENINTERPRETABILITY_STOP_FILE": stop}):
    ...         print(stop_asked(None), stop_asked(marker), stop_asked(marker))
    Stopping: asked to stop (--stop).
    False True False
    """
    from openinterpretability.loops.experiment_loop import stop_file

    if stop_file().exists():
        print(f"Stopping: {stop_file()} exists.")
        return True
    if marker is not None and marker.exists():
        marker.unlink(missing_ok=True)  # pragma: no mutate, equivalent: it exists
        print("Stopping: asked to stop (--stop).", flush=True)  # pragma: no mutate, equivalent
        return True
    return False


def loop_stop_marker(worktree: Path) -> Path | None:
    """The path of the stop marker that ``experiment-loop.sh --stop`` touches for a worktree.

    Args:
        worktree: The loop's worktree.

    Returns:
        ``<git dir>/loop-stop``, or ``None`` when ``worktree`` is not in a git checkout.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     print(loop_stop_marker(Path(tmp)))
    None
    >>> loop_stop_marker(Path(__file__).parent).name
    'loop-stop'
    """
    git = ["git", "-C", str(worktree), "rev-parse", "--absolute-git-dir"]
    done = subprocess.run(git, capture_output=True, text=True)
    return Path(done.stdout.strip()) / STOP_MARKER if done.returncode == 0 else None


PRIORITY_WAIT_SECONDS = 300  # between draws while every priority unit is claimed (#10581)
PRIORITY_WAITS = 12  # an hour of waits, then the loop stops: the list may be done


def priority_draw(draw_once, sleep, say, stopped=lambda: False):
    """Draw until the draw is a priority unit, waiting while every free one is claimed.

    A priority draw is the one that takes its unit's lock (``choice.locked``). Any other
    draw is put back, and the loop waits and draws again (``loop --priority-only``, #10581).

    Args:
        draw_once: Draws once and returns a :class:`~openinterpretability.planning.planner.Plan`.
        sleep: Waits a number of seconds.
        say: Prints one progress line.
        stopped: True when the loop must stop, so the wait ends at once (#11895).

    Returns:
        The first priority draw. ``None`` if none comes in :data:`PRIORITY_WAITS` waits,
        or the loop must stop.

    >>> from types import SimpleNamespace as N
    >>> free = N(choice=N(locked=True))
    >>> priority_draw(lambda: free, print, print) is free
    True
    """
    for _ in range(PRIORITY_WAITS):
        plan = draw_once()
        if plan.choice.locked:
            return plan
        if stopped():
            return None
        say(f"no priority unit is free; drawing again in {PRIORITY_WAIT_SECONDS // 60} min")
        sleep(PRIORITY_WAIT_SECONDS)
    return None


HEAD_WAIT_SECONDS = 60  # the longest wait for GitHub to show a push on the PR (#11406)
HEAD_POLL_SECONDS = 3  # the time between two reads of the PR's head


def mark_ready(url: str | None = None, sh=None, sleep=None) -> None:
    """Mark the PR ready, after GitHub shows the local HEAD as the PR's head (#11406).

    GitHub can send the ``ready_for_review`` event before it has processed the last push.
    Then the event carries the old head, and ``auto-merge.yml`` fails to merge. No later
    event tries again. So this waits up to :data:`HEAD_WAIT_SECONDS` for the push, and then
    marks the PR ready in either case.

    Args:
        url: The PR's URL, or None for the PR of the checked-out branch.
        sh: Runs one command and returns its output, by default ``experiment_loop.sh``.
        sleep: Waits a number of seconds, by default :func:`time.sleep`.

    >>> calls = []
    >>> mark_ready("u", sh=lambda args: calls.append(args) or "abc", sleep=print)
    >>> calls[-1]
    ['gh', 'pr', 'ready', 'u']
    """
    from openinterpretability.loops import experiment_loop

    sh = sh or experiment_loop.sh
    sleep = sleep or time.sleep
    target = [url] if url else []
    view = ["gh", "pr", "view", *target, "--json", "headRefOid", "-q", ".headRefOid"]
    polls = HEAD_WAIT_SECONDS // HEAD_POLL_SECONDS
    head = sh(["git", "rev-parse", "HEAD"]) if polls else None
    for _ in range(polls):
        if sh(view) == head:
            break
        sleep(HEAD_POLL_SECONDS)
    sh(["gh", "pr", "ready", *target])


def transient(exc: BaseException) -> bool:
    """Whether ``exc`` is a rate limit or a network error, which a later try can get past.

    Args:
        exc: The error that ended the draw.

    Returns:
        True for a rate limit or a network error, else False.

    Examples:
        >>> transient(OSError("Connection reset by peer")), transient(ValueError("bad"))
        (True, False)
    """
    from openinterpretability.loops.rate_limits import is_network_error, is_rate_limit

    return is_rate_limit(exc) or is_network_error(exc)


def rest_unit(key: str, exc: BaseException) -> None:
    """Lock the unit ``key`` after its draw failed with ``exc``, unless the failure is transient.

    A failure that is not transient comes back on the next draw of the unit. Before, that
    draw came at once, from this slot or another one. Five slots each used up their 50
    failures in minutes on three units (#12273). The lock lasts
    :data:`~openinterpretability.planning.planner_claims.LOCK_HOURS`, so draws go to other units.

    Args:
        key: The unit's claim key.
        exc: The error that ended the draw.

    Examples:
        >>> rest_unit("k", OSError("Connection refused"))  # transient: nothing is locked
    """
    if not transient(exc):
        from openinterpretability.planning.planner_claims import take_lock

        take_lock(key)


@contextmanager
def lock_released_on_failure(choice, key: str):
    """Release the draw's lock on ``key`` if the block fails transiently before the claim.

    A draw locks its priority unit until its pull request claims it. A network error or a
    rate limit releases the lock, so another draw can take the unit (#11895). Any other
    failure keeps the unit locked (:func:`rest_unit`), because it comes back (#12273).

    Args:
        choice: The draw's candidate. Only a ``locked`` one holds a lock.
        key: The unit's claim key.

    Yields:
        Nothing. The block runs inside.

    Examples:
        >>> from types import SimpleNamespace as N
        >>> with lock_released_on_failure(N(locked=False), "k"):
        ...     pass
    """
    try:
        yield
    except BaseException as exc:
        if not transient(exc):
            rest_unit(key, exc)
        elif getattr(choice, "locked", False):
            from openinterpretability.planning.planner_claims import release_lock

            release_lock(key)
        raise


def proposer_of(record_path: str | None) -> str | None:
    """The proposer model of the record at ``record_path``, if there is one.

    Args:
        record_path: Path to an audit record JSON file, or ``None``.

    Returns:
        The record's submitting agent model, or None when there is no record.

    Examples:
        >>> proposer_of(None) is None
        True
    """
    from openinterpretability.core.schemas import AuditRecord

    if not record_path or not Path(record_path).exists():
        return None
    record = AuditRecord.model_validate_json(Path(record_path).read_text())
    return record.submission.submitting_agent_model


OOM_RETRIES = 2  # in-process CUDA OOM retries, shrinking batches by SMALLER_BATCHES each time


def _run_cli_with_oom_retry(cli, args: list[str]) -> None:
    """Run ``cli.main`` in-process, retrying retryable CUDA OOMs with smaller batches (#13485).

    Args:
        cli: Click CLI group to invoke.
        args: CLI arguments after ``open-interpretability``.
    """
    from openinterpretability import runner_cache
    from openinterpretability.harness import devices
    from openinterpretability.loops import experiment_loop

    previous = os.environ.get(devices.BATCH_SCALE_ENV)
    attempt = 0
    try:
        while True:
            try:
                cli.main(args=args, prog_name="open-interpretability", standalone_mode=False)
                return
            except SystemExit as exc:
                if exc.code not in (0, None):
                    msg = f"`openinterpretability {args[0]}` exited {exc.code}"
                    raise experiment_loop.LoopError(msg) from exc
                return
            except Exception as exc:
                if (
                    attempt >= OOM_RETRIES
                    or devices.gpu_failed(exc) != "CUDA"
                    or not devices.out_of_memory(exc)
                ):
                    raise
                # Free aborted tensors and retry with smaller batches before abandoning the PR.
                attempt += 1
                runner_cache.release_gpu_memory()
                scale = devices.batch_scale() * devices.SMALLER_BATCHES
                os.environ[devices.BATCH_SCALE_ENV] = str(scale)
                experiment_loop.say(
                    f"CUDA out of memory; retrying `{args[0]}` with batches {scale}x smaller"
                )
    finally:
        if previous is None:
            os.environ.pop(devices.BATCH_SCALE_ENV, None)
        else:
            os.environ[devices.BATCH_SCALE_ENV] = previous

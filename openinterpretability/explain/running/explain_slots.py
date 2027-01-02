"""What the slots of one ``explain --run --parallel N`` share (#7389).

Each slot is its own process, in its own worktree. After a session, the loop's steps run
git and read files in the process's working directory, so threads can't share one. The
slots share a run directory. Under a lock, :class:`SharedDraws` keeps two things there:
the unit that each slot runs now, with the slot's pid, and the attempts of each unit. So
two slots never run one unit at once, and ``--max-attempts`` counts across the slots.

The slots' sessions share one model worker, which :func:`run_slots` starts and stops
(#9224). Before it starts each slot, it waits while free memory is under
:data:`SLOT_MIN_FREE_GIB`.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

RUN_DIR_ENV = "OPENINTERPRETABILITY_EXPLAIN_RUN_DIR"  # set by the parent for its slots
SLOT_ENV = "OPENINTERPRETABILITY_EXPLAIN_SLOT"  # the slot's number, for its progress lines
# A slot starts only when this much memory is free: a session, its subagents and its share
# of the worker's scans. The shared worker holds the model once (#9224).
SLOT_MIN_FREE_GIB = 4
DEFAULT_PARALLEL = 2  # measured default for bare --parallel (docs/analyses/parallel-batches.md)
MEMORY_POLL_SECONDS = 15  # how often a slot that waits for memory checks again


def alive(pid: int) -> bool:
    """Whether a process with ``pid`` runs.

    Args:
        pid: The process id.

    Returns:
        True if it runs, or if it runs as another user.

    Examples:
        >>> alive(os.getpid())
        True
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it runs, as someone else
        return True
    return True


@dataclass
class SharedDraws:
    """The holds and attempts that the slots of one run share, in ``root``."""

    root: Path
    pid: int = field(default_factory=os.getpid)

    @contextmanager
    def locked(self) -> Iterator[dict]:
        """Hold the run's lock, and give its state to read and change.

        Yields:
            ``{"holds": {slug: pid}, "attempts": {slug: n}}``. Changes are saved on exit.

        Examples:
            >>> draws = SharedDraws(Path(getfixture("tmp_path")), pid=os.getpid())
            >>> with draws.locked() as state:
            ...     state
            {'holds': {}, 'attempts': {}, 'started': 0, 'reached': False}
        """
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / "state.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            state.setdefault("holds", {})
            state.setdefault("attempts", {})
            state.setdefault("started", 0)
            state.setdefault("reached", False)
            yield state
            path.write_text(json.dumps(state, sort_keys=True))

    def others(self, state: dict) -> set[str]:
        """The units that another live slot holds.

        Args:
            state: The state that :meth:`locked` gives.

        Returns:
            Their slugs.

        Examples:
            >>> mine = SharedDraws(Path("unused"), pid=os.getpid())
            >>> mine.others({"holds": {"u": os.getpid(), "v": os.getppid()}})
            {'v'}
        """
        return {s for s, pid in state["holds"].items() if pid != self.pid and alive(pid)}

    def take(self, state: dict, slug: str) -> None:
        """Hold ``slug`` for this slot, count one attempt and experiment, drop older holds.

        Args:
            state: The state that :meth:`locked` gives.
            slug: The unit that this slot runs next.

        Examples:
            >>> state = {"holds": {"u": 7}, "attempts": {"u": 1}, "started": 1}
            >>> SharedDraws(Path("unused"), pid=7).take(state, "v")
            >>> state
            {'holds': {'v': 7}, 'attempts': {'u': 1, 'v': 1}, 'started': 2}
        """
        self.release(state)
        state["holds"][slug] = self.pid
        state["attempts"][slug] = state["attempts"].get(slug, 0) + 1
        state["started"] += 1

    def release(self, state: dict) -> None:
        """Drop this slot's holds: its last session ended, so its PR claims the unit now.

        Args:
            state: The state that :meth:`locked` gives.

        Examples:
            >>> state = {"holds": {"u": 7, "v": 8}}
            >>> SharedDraws(Path("unused"), pid=7).release(state)
            >>> state
            {'holds': {'v': 8}}
        """
        state["holds"] = {s: pid for s, pid in state["holds"].items() if pid != self.pid}

    def give_back(self, slug: str) -> None:
        """Give back an attempt, started count, and hold of a run that did nothing (#6066).

        Args:
            slug: The unit.

        Examples:
            >>> draws = SharedDraws(Path(getfixture("tmp_path")), pid=os.getpid())
            >>> with draws.locked() as state:
            ...     draws.take(state, "u")
            >>> draws.give_back("u")
            >>> with draws.locked() as state:
            ...     state
            {'attempts': {'u': 0}, 'holds': {}, 'reached': False, 'started': 0}
        """
        with self.locked() as state:
            if state["attempts"].get(slug, 0) > 0:
                state["attempts"][slug] -= 1
                state["started"] = max(0, state["started"] - 1)
            self.release(state)

    def mark_reached(self) -> None:
        """Record that the run reached ``--target`` so other slots stop starting work (#6060).

        Examples:
            >>> draws = SharedDraws(Path(getfixture("tmp_path")), pid=1)
            >>> draws.mark_reached()
            >>> with draws.locked() as state:
            ...     state["reached"]
            True
        """
        with self.locked() as state:
            state["reached"] = True
            self.release(state)

    def stop_reason(self, state: dict, limit: int, target: float) -> str | None:
        """Why a slot should stop starting work from shared state, releasing any hold (#6060).

        Args:
            state: The state that :meth:`locked` gives.
            limit: ``--run N`` cap across all slots, or 0 for no cap.
            target: ``--target`` coverage share.

        Returns:
            A stop message when the target was reached or the shared limit is hit, else None.

        Examples:
            >>> d = SharedDraws(Path("unused"), pid=1)
            >>> d.stop_reason({"holds": {}, "started": 2, "reached": False}, 2, 0.9)
            'ran 2 experiments.'
            >>> d.stop_reason({"holds": {}, "started": 1, "reached": True}, 5, 0.9)
            'the measure reached the target 90%.'
            >>> d.stop_reason({"holds": {}, "started": 1, "reached": False}, 5, 0.9) is None
            True
        """
        if state["reached"]:
            self.release(state)
            return f"the measure reached the target {target:.0%}."
        if limit and state["started"] >= limit:
            self.release(state)
            return f"ran {state['started']} experiments."
        return None

    def check_stop(self, limit: int, target: float) -> str | None:
        """Lock shared state and return :meth:`stop_reason`, or None (#6060).

        Args:
            limit: ``--run N`` cap across all slots, or 0 for no cap.
            target: ``--target`` coverage share.

        Returns:
            A stop message if the shared run has finished, else None.

        Examples:
            >>> draws = SharedDraws(Path(getfixture("tmp_path")), pid=1)
            >>> draws.check_stop(2, 0.9) is None
            True
        """
        with self.locked() as state:
            return self.stop_reason(state, limit, target)


def slot() -> int:
    """This process's slot in a parallel run.

    Returns:
        The slot's number, from 1, or 0 outside a parallel run.

    Examples:
        >>> os.environ.get(SLOT_ENV) is None and slot() == 0
        True
    """
    return int(os.environ.get(SLOT_ENV) or 0)


def _slot_worktree_path(repo: Path, k: int) -> Path:
    """Sibling worktree path ``<repo>-loop-<k>`` for slot ``k``.

    Args:
        repo: Repository root directory.
        k: Slot number (2 or higher).

    Returns:
        Sibling worktree path.
    """
    return repo.parent / f"{repo.name}-loop-{k}"


def slot_worktree() -> Path | None:
    """The loop worktree of this slot: ``<repo>-loop-<k>`` for slot 2 and up.

    Slot 1, and a run that isn't parallel, keep the loop's own worktree (None).

    Returns:
        The worktree's path, or None.

    Examples:
        >>> slot_worktree() is None  # outside a parallel run
        True
    """
    if slot() < 2:
        return None
    from openinterpretability.cli.runs.cli_loop import _git

    repo = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    return _slot_worktree_path(repo, slot())


def cleanup_worktrees(n: int, repo: Path | None = None, run_git=None) -> list[Path]:
    """Remove extra worktrees ``<repo>-loop-2``..``<repo>-loop-<n>`` after a parallel run (#6060).

    Args:
        n: Total slot count.
        repo: Repository root, or None to resolve from git.
        run_git: Subprocess runner for tests; defaults to :func:`subprocess.run`.

    Returns:
        Worktree paths that existed and were passed to ``git worktree remove``.

    Examples:
        >>> cleanup_worktrees(1)
        []
    """
    import subprocess

    if n < 2:
        return []
    if repo is None:
        import click

        from openinterpretability.cli.runs.cli_loop import _git

        try:
            repo = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
        except click.ClickException:
            return []
    runner = run_git or subprocess.run
    removed = []
    # Slot 1 keeps the shared loop worktree; only extra slot worktrees (2..n) are removed.
    for k in range(2, n + 1):
        wt = _slot_worktree_path(repo, k)
        if wt.exists():
            runner(
                ["git", "worktree", "remove", "--force", str(wt)],
                check=False,
                capture_output=True,
            )
            removed.append(wt)
    return removed


def from_env() -> SharedDraws | None:
    """The run's shared draws, when this process is a slot of a parallel run.

    Returns:
        The shared draws, or None outside a parallel run.

    Examples:
        >>> from_env() is None  # outside a parallel run
        True
    """
    root = os.environ.get(RUN_DIR_ENV)
    return SharedDraws(Path(root)) if root else None


def child_args(argv: list[str]) -> list[str]:
    """``argv`` without ``--parallel N``, for a slot's own command.

    Args:
        argv: The parent's arguments, without the program.

    Returns:
        The same arguments, less ``--parallel`` and its value.

    Examples:
        >>> child_args(["explain", "--parallel", "3", "--run", "--", "a prompt"])
        ['explain', '--run', '--', 'a prompt']
        >>> child_args(["explain", "--parallel=3", "--", "--parallel"])
        ['explain', '--', '--parallel']
        >>> child_args(["loop", "--parallel", "--ask", "deepseek"])
        ['loop', '--ask', 'deepseek']
    """
    out, rest = [], list(argv)
    while rest:
        arg = rest.pop(0)
        if arg == "--":  # what follows is the prompt, as it is
            return [*out, arg, *rest]
        if arg == "--parallel":
            if rest and rest[0].isdigit():
                rest.pop(0)
        elif not arg.startswith("--parallel="):
            out.append(arg)
    return out


def wait_for_memory(free, sleep, slot: int) -> None:
    """Wait while less than :data:`SLOT_MIN_FREE_GIB` of memory is free (#9224).

    Args:
        free: Gives the free memory in bytes, or None when it can't be read.
        sleep: Waits :data:`MEMORY_POLL_SECONDS`.
        slot: The slot that waits, for the message.

    Examples:
        >>> left = iter([2**30, 8 * 2**30])
        >>> wait_for_memory(lambda: next(left), lambda s: None, 3)
        slot 3: waits for 4 GiB of free memory (1.0 GiB free)
        >>> wait_for_memory(lambda: None, lambda s: 1 / 0, 3)  # unknown: don't wait
    """
    told = False  # pragma: no mutate, equivalent: None is falsy too
    while (left := free()) is not None and left < SLOT_MIN_FREE_GIB * 2**30:
        if not told:
            print(f"slot {slot}: waits for {SLOT_MIN_FREE_GIB} GiB of free memory "
                  f"({left / 2**30:.1f} GiB free)", flush=True)  # fmt: skip
            told = True
        sleep(MEMORY_POLL_SECONDS)


def run_slots(n: int, argv: list[str], popen=None, now=None, worker=None, free=None,
              sleep=None, prefix: str = "explain-run") -> int:  # fmt: skip
    """Run the command in ``n`` slots, each its own process, and wait for them (#7389).

    The run's directory is ``logs/<prefix>-<time>/``. It holds the shared draws and each
    slot's output in ``slot-<k>.out`` and ``slot-<k>.err``. The slots' sessions share one
    model worker, whose log is ``worker.log`` (#9224).

    Args:
        n: The number of slots.
        argv: The parent's ``sys.argv``.
        popen: Starts a process (``subprocess.Popen``); a test passes its own.
        now: The time that names the run's directory; now by default.
        worker: Runs the shared worker for a log path and yields its variables;
            :func:`~.model_worker.shared_worker` by default.
        free: Gives the free memory in bytes; :func:`~.harness.memory.available_bytes`.
        sleep: Waits while memory is short; ``time.sleep`` by default.
        prefix: Directory prefix under ``logs/`` (``explain-run`` or ``loop-run``).

    Returns:
        The worst exit code of the slots.
    """
    import subprocess
    import time
    from datetime import UTC, datetime

    popen = popen or subprocess.Popen
    sleep = sleep or time.sleep
    if worker is None:
        from openinterpretability.model_worker import shared_worker as worker
    if free is None:
        from openinterpretability.harness.memory import available_bytes as free
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    root = (Path("logs") / f"{prefix}-{stamp}").resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        with worker(root / "worker.log") as shared:
            procs = _start_slots(n, argv, root, shared, popen, free, sleep)
            codes = [p.wait() for p in procs]
    finally:
        cleanup_worktrees(n)
    for k, code in enumerate(codes, start=1):
        # The parent exits next, which flushes too, so no test can see this flush.
        print(f"slot {k} exited {code}", flush=True)  # pragma: no mutate, equivalent: see above
    return max(codes)


def _start_slots(n, argv, root, shared, popen, free, sleep) -> list:
    """Start the ``n`` slots of :func:`run_slots`, each when memory allows.

    Args:
        n: The number of slots.
        argv: The parent's ``sys.argv``.
        root: The run's directory.
        shared: The shared worker's variables.
        popen: Starts a process.
        free: Gives the free memory in bytes.
        sleep: Waits while memory is short.

    Returns:
        The slots' processes, in order.
    """
    procs = []
    for k in range(1, n + 1):
        wait_for_memory(free, sleep, k)
        env = {**os.environ, **shared, RUN_DIR_ENV: str(root), SLOT_ENV: str(k)}
        with (
            open(root / f"slot-{k}.out", "w") as out,
            open(root / f"slot-{k}.err", "w") as err,
        ):
            procs.append(popen([argv[0], *child_args(argv[1:])], env=env, stdout=out, stderr=err))
        print(f"slot {k}: {root}/slot-{k}.out", flush=True)
    return procs


def start(n: int, run, single: bool) -> None:
    """Check that ``--parallel N`` can run, then run the slots and exit with their code (#6060).

    Args:
        n: ``--parallel``.
        run: ``--run``, None without it.
        single: Whether an option that runs in one process was given: ``--complete``,
            ``--record``, ``--local`` or ``--patch``.

    Raises:
        click.UsageError: The options don't allow slots.
        SystemExit: Always, with the worst exit code of the slots.
    """
    import sys

    import click

    if run is None or single:
        raise click.UsageError("--parallel takes --run alone: no --complete, --record, --local "
                               "or --patch")  # fmt: skip
    raise SystemExit(run_slots(n, sys.argv))

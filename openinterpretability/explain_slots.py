"""What the slots of one ``explain --run --parallel N`` share (#7389).

Each slot is its own process, in its own worktree. After a session, the loop's steps run
git and read files in the process's working directory, so threads can't share one. The
slots share a run directory. Under a lock, :class:`SharedDraws` keeps two things there:
the unit that each slot runs now, with the slot's pid, and the attempts of each unit. So
two slots never run one unit at once, and ``--max-attempts`` counts across the slots.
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
            >>> import tempfile
            >>> draws = SharedDraws(Path(tempfile.mkdtemp()), pid=os.getpid())
            >>> with draws.locked() as state:
            ...     state
            {'holds': {}, 'attempts': {}}
        """
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.root / "state.json"
            state = json.loads(path.read_text()) if path.exists() else {}
            state.setdefault("holds", {})
            state.setdefault("attempts", {})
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
        """Hold ``slug`` for this slot, count one attempt, and drop this slot's other holds.

        Args:
            state: The state that :meth:`locked` gives.
            slug: The unit that this slot runs next.

        Examples:
            >>> state = {"holds": {"u": 7}, "attempts": {"u": 1}}
            >>> SharedDraws(Path("unused"), pid=7).take(state, "v")
            >>> state
            {'holds': {'v': 7}, 'attempts': {'u': 1, 'v': 1}}
        """
        self.release(state)
        state["holds"][slug] = self.pid
        state["attempts"][slug] = state["attempts"].get(slug, 0) + 1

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
        """Give back an attempt of a session that ran nothing (#6066).

        Args:
            slug: The unit.

        Examples:
            >>> import tempfile
            >>> draws = SharedDraws(Path(tempfile.mkdtemp()), pid=os.getpid())
            >>> with draws.locked() as state:
            ...     draws.take(state, "u")
            >>> draws.give_back("u")
            >>> with draws.locked() as state:
            ...     state
            {'attempts': {'u': 0}, 'holds': {}}
        """
        with self.locked() as state:
            if state["attempts"].get(slug, 0) > 0:
                state["attempts"][slug] -= 1
            self.release(state)


def slot() -> int:
    """This process's slot in a parallel run.

    Returns:
        The slot's number, from 1, or 0 outside a parallel run.

    Examples:
        >>> os.environ.get(SLOT_ENV) is None and slot() == 0
        True
    """
    return int(os.environ.get(SLOT_ENV) or 0)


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
    from openinterpretability.cli_loop import _git

    repo = Path(_git("rev-parse", "--path-format=absolute", "--git-common-dir")).parent
    return repo.parent / f"{repo.name}-loop-{slot()}"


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
    """
    out, rest = [], list(argv)
    while rest:
        arg = rest.pop(0)
        if arg == "--":  # what follows is the prompt, as it is
            return [*out, arg, *rest]
        if arg == "--parallel":
            rest.pop(0)
        elif not arg.startswith("--parallel="):
            out.append(arg)
    return out


def run_slots(n: int, argv: list[str], popen=None, now=None) -> int:
    """Run the command in ``n`` slots, each its own process, and wait for them (#7389).

    The run's directory is ``logs/explain-run-<time>/``. It holds the shared draws, and
    each slot's output in ``slot-<k>.out`` and ``slot-<k>.err``.

    Args:
        n: The number of slots.
        argv: The parent's ``sys.argv``.
        popen: Starts a process (``subprocess.Popen``); a test passes its own.
        now: The time that names the run's directory; now by default.

    Returns:
        The worst exit code of the slots.
    """
    import subprocess
    from datetime import UTC, datetime

    popen = popen or subprocess.Popen
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    root = (Path("logs") / f"explain-run-{stamp}").resolve()
    root.mkdir(parents=True, exist_ok=True)
    procs = []
    for k in range(1, n + 1):
        env = {**os.environ, RUN_DIR_ENV: str(root), SLOT_ENV: str(k)}
        with open(root / f"slot-{k}.out", "w") as out, open(root / f"slot-{k}.err", "w") as err:
            procs.append(popen([argv[0], *child_args(argv[1:])], env=env, stdout=out, stderr=err))
        print(f"slot {k}: {root}/slot-{k}.out", flush=True)
    codes = [p.wait() for p in procs]
    for k, code in enumerate(codes, start=1):
        # The parent exits next, which flushes too, so no test can see this flush.
        print(f"slot {k} exited {code}", flush=True)  # pragma: no mutate, equivalent: see above
    return max(codes)


def start(n: int, run, single: bool, litellm: bool) -> None:
    """Check that ``--parallel N`` can run, then run the slots and exit with their code.

    Args:
        n: ``--parallel``.
        run: ``--run``, None without it.
        single: Whether an option that runs in one process was given: ``--complete``,
            ``--record``, ``--local`` or ``--patch``.
        litellm: Whether ``--proposer``, ``--reviewer`` or ``--provider`` was given.

    Raises:
        click.UsageError: The options don't allow slots.
        SystemExit: Always, with the worst exit code of the slots.
    """
    import sys

    import click

    if run is None or single:
        raise click.UsageError("--parallel takes --run alone: no --complete, --record, --local "
                               "or --patch")  # fmt: skip
    if litellm:
        raise click.UsageError("--parallel runs Claude Code sessions: drop --proposer, "
                               "--reviewer and --provider")  # fmt: skip
    raise SystemExit(run_slots(n, sys.argv))

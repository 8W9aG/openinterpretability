"""One heavy job at a time on this machine, when it is turned on (issue #3247).

Loops in different checkouts and sessions share one machine. The device planner
(``openinterpretability.harness.runtime.devices``) moves a job off a busy GPU. That is not enough
when every
device is busy, or when the test suite runs beside a scan. With
``OPENINTERPRETABILITY_HEAVY_LOCK=1``, model loads and ``make test`` take an exclusive lock on one
file first, so they queue.

- The file is ``$OPENINTERPRETABILITY_HEAVY_LOCK_FILE``, by default
  ``~/.cache/openinterpretability/heavy.lock``.
- The lock is ``fcntl.flock``, because macOS has no ``flock(1)``. It ends when its process
  ends, so a crash can't leave it held.
- A process that loads a model holds the lock until it exits (:func:`hold_for_process`),
  because the model stays in memory until then.
- A holder sets ``OPENINTERPRETABILITY_HEAVY_LOCK_HELD`` to its process id. Its child processes see
  it and skip the lock, so the tests under ``make test`` don't wait for their own parent.

``python -m openinterpretability.core.heavy_lock <command> …`` runs a command under the lock. The
Makefile's ``test`` target uses it.

``OPENINTERPRETABILITY_HEAVY_LOCK=memory`` selects a cap by memory (issue #3604). It replaces the
exclusive lock. A model load then takes the lock file only while it waits for memory and loads
(:func:`memory_slot`). It goes ahead when the free memory is at least what the load needs.
So several loops share one machine when their models fit together. ``make test`` waits for
:data:`TEST_NEED_BYTES` of free memory, and its child processes skip the check.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

ENABLE_ENV = "OPENINTERPRETABILITY_HEAVY_LOCK"  # "1" turns the lock on, "memory" the cap
MEMORY_MODE = "memory"  # the value of ENABLE_ENV that selects the cap by memory (#3604)
FILE_ENV = "OPENINTERPRETABILITY_HEAVY_LOCK_FILE"
HELD_ENV = "OPENINTERPRETABILITY_HEAVY_LOCK_HELD"  # set by a holder for its child processes

_held: TextIO | None = None  # this process's open lock file, while it holds the lock

POLL_SECONDS = 10  # how often a load that waits for memory reads the free memory again
TEST_NEED_BYTES = 4 * 2**30  # the free memory that `make test` waits for in memory mode


def enabled() -> bool:
    """Whether ``OPENINTERPRETABILITY_HEAVY_LOCK`` turns the lock on.

    Returns:
        True when the environment variable is ``1``, ``true``, ``yes`` or ``on``.
    """
    value = os.environ.get(ENABLE_ENV, "")  # pragma: no mutate, equivalent: unset is off
    return value.lower() in ("1", "true", "yes", "on")


def memory_cap() -> bool:
    """Whether ``OPENINTERPRETABILITY_HEAVY_LOCK`` selects the cap by memory.

    Returns:
        True when the environment variable is ``memory``, in any case.

    Examples:
        >>> getfixture("monkeypatch").setenv(ENABLE_ENV, "Memory")
        >>> memory_cap(), enabled()
        (True, False)
    """
    value = os.environ.get(ENABLE_ENV, "")  # pragma: no mutate, equivalent: unset is off
    return value.lower() == MEMORY_MODE


def lock_file() -> Path:
    """``$OPENINTERPRETABILITY_HEAVY_LOCK_FILE``, else ``<cache folder>/heavy.lock``.

    Returns:
        Path to the lock file used by :func:`heavy_job` and :func:`hold_for_process`.
    """
    if value := os.environ.get(FILE_ENV):
        return Path(value)
    from openinterpretability.core.legacy_names import cache_base

    return cache_base() / "heavy.lock"


def _needed() -> bool:
    """On, not already held by this process, and not held for us by a parent."""
    return enabled() and _held is None and not os.environ.get(HELD_ENV)


def _acquire() -> TextIO:
    """Open the lock file and lock it, waiting if another process holds it."""
    path = lock_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.seek(0)
        holder = handle.read().strip() or "another process"
        print(f"Waiting for the heavy-job lock ({path}), held by {holder}…", file=sys.stderr)
        fcntl.flock(handle, fcntl.LOCK_EX)
    handle.seek(0)
    handle.truncate()
    handle.write(f"process {os.getpid()}\n")
    handle.flush()
    os.environ[HELD_ENV] = str(os.getpid())
    return handle


def _release(handle: TextIO) -> None:
    """Clear the held marker and close the lock file so the OS releases it.

    Args:
        handle: Open lock file handle returned by :func:`_acquire`.
    """
    os.environ.pop(HELD_ENV, None)
    handle.close()  # closing the file releases the flock


def hold_for_process() -> None:
    """Take the lock for the rest of this process, if it is on and not yet held.

    The operating system releases it when the process exits.
    """
    global _held
    if _needed():
        _held = _acquire()


@contextmanager
def heavy_job() -> Iterator[None]:
    """Hold the lock for a block, if it is on and not yet held.

    Yields:
        None once the heavy-job lock is held or skipped.
    """
    global _held
    if not _needed():
        yield
        return
    _held = _acquire()
    try:
        yield
    finally:
        handle, _held = _held, None
        _release(handle)


def _gib(size: int) -> str:
    """``size`` bytes as GiB with one decimal place, for the wait message.

    Args:
        size: A number of bytes.

    Returns:
        The size such as ``"3.0 GiB"``.

    Examples:
        >>> _gib(3 * 2**30)
        '3.0 GiB'
    """
    return f"{size / 2**30:.1f} GiB"


def wait_for_memory(
    need: int | None,
    total: int | None,
    free: Callable[[], int | None],
    sleep: Callable[[float], None] | None = None,
) -> None:
    """Return when ``free()`` is at least ``need`` bytes, and check again each poll before.

    It returns at once when ``need`` or the free memory is not known, or when ``need`` is
    more than ``total``. Such a load streams from disk, so a wait for it would never end.
    It names the shortfall on stderr once, when it starts to wait.

    Args:
        need: Bytes that the job needs, or ``None`` when not known.
        total: Total bytes of the device, or ``None`` when not known.
        free: Reads the free bytes now, or ``None`` when they can't be read.
        sleep: Waits the given seconds between two checks. Default: ``time.sleep``.

    Examples:
        >>> free = iter([5, 10])
        >>> waits = []
        >>> wait_for_memory(10, None, lambda: next(free), waits.append)
        >>> waits
        [10]
    """
    if need is None or (total is not None and need > total):
        return
    available = free()
    if available is not None and available < need:
        print(
            f"Waiting for memory: the job needs {_gib(need)}, and {_gib(available)} is "
            f"free ({ENABLE_ENV}={MEMORY_MODE}).",
            file=sys.stderr,
        )
    while available is not None and available < need:
        (sleep or time.sleep)(POLL_SECONDS)
        available = free()


@contextmanager
def memory_slot(
    budget: Callable[[], tuple[int | None, int | None]],
    free: Callable[[], int | None],
    sleep: Callable[[float], None] | None = None,
) -> Iterator[None]:
    """In memory mode, hold the lock file while the job waits for memory and runs the block.

    Only one process at a time waits and loads. So the next load reads the free memory after
    this one has taken its part. Outside memory mode, or in a child of a holder, it does
    nothing and doesn't call ``budget``.

    Args:
        budget: Gives the bytes that the job needs and the device's total bytes.
        free: Reads the free bytes now (:func:`wait_for_memory`).
        sleep: Waits the given seconds between two checks. Default: ``time.sleep``.

    Yields:
        None once the memory is free, or at once when the cap is off.

    Examples:
        >>> getfixture("monkeypatch").delenv(ENABLE_ENV, raising=False)
        >>> with memory_slot(lambda: (1, 1), lambda: 0):  # off: no wait, no lock file
        ...     "loaded"
        'loaded'
    """
    if not memory_cap() or os.environ.get(HELD_ENV):
        yield
        return
    handle = _acquire()
    try:
        wait_for_memory(*budget(), free, sleep)
        yield
    finally:
        _release(handle)


def system_free_bytes() -> int | None:
    """Free RAM plus free swap on this machine, or ``None`` when psutil can't read them.

    ``harness.memory`` reads it here too. This module doesn't import torch, so ``make test``
    starts fast.

    Returns:
        Free bytes, or ``None`` when they can't be read.

    Examples:
        >>> import psutil
        >>> mp = getfixture("monkeypatch")
        >>> mp.setattr(psutil, "virtual_memory", lambda: type("M", (), {"available": 3}))
        >>> mp.setattr(psutil, "swap_memory", lambda: type("S", (), {"free": 2}))
        >>> system_free_bytes()
        5
    """
    try:
        import psutil

        return int(psutil.virtual_memory().available + psutil.swap_memory().free)
    except Exception:  # psutil missing or an unsupported platform
        return None


def main(argv: list[str]) -> int:
    """Run ``argv`` as a command under the lock, and return its exit code.

    Args:
        argv: Command and arguments to run while holding the heavy lock.

    Returns:
        The child process exit code, or ``2`` when ``argv`` is empty.
    """
    if not argv:
        print(
            "usage: python -m openinterpretability.core.heavy_lock <command> [args …]",
            file=sys.stderr,
        )
        return 2
    if memory_cap():  # the children see HELD_ENV and skip their own checks
        with memory_slot(lambda: (TEST_NEED_BYTES, None), system_free_bytes):
            pass
        os.environ[HELD_ENV] = str(os.getpid())  # set after the slot, which clears it at its end
        try:
            return subprocess.run(argv, check=False).returncode  # pragma: no mutate, equivalent
        finally:
            os.environ.pop(HELD_ENV, None)
    with heavy_job():
        return subprocess.run(argv, check=False).returncode  # pragma: no mutate, equivalent


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

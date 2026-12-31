"""``git fetch origin main``, tried again while another process holds a ref's lock (#7533).

The worktrees of one repository share its refs. Several loops, or the slots of a parallel
``explain --run``, can fetch at once. Then one can fail with ``cannot lock ref
'refs/remotes/origin/main'``, because another is updating that ref. The fetch then works
a moment later, so :func:`fetch_main` waits and tries again. Any other failure is returned
at once.
"""

from __future__ import annotations

import subprocess
import time

LOCK_ERROR = "cannot lock ref"
TRIES = 5  # with waits of 1, 2, 3 and 4 s between them
WAIT_SECONDS = 1.0


def fetch_main(run=None, wait=None) -> str:
    """Run ``git fetch --quiet origin main`` in the current directory.

    Args:
        run: A stand-in for ``subprocess.run``, which is looked up at the call, so that a
            test's patch of it applies.
        wait: A stand-in for ``time.sleep``.

    Returns:
        git's error output when the fetch still fails, else an empty string.

    >>> from types import SimpleNamespace
    >>> answers = [SimpleNamespace(returncode=1, stderr="error: cannot lock ref 'x'"),
    ...            SimpleNamespace(returncode=0, stderr="")]
    >>> waits = []
    >>> fetch_main(run=lambda *a, **k: answers.pop(0), wait=waits.append), waits
    ('', [1.0])
    """
    run, wait = run or subprocess.run, wait or time.sleep
    command = ["git", "fetch", "--quiet", "origin", "main"]
    for attempt in range(1, TRIES):
        done = run(command, capture_output=True, text=True, check=False)
        if done.returncode == 0 or LOCK_ERROR not in done.stderr:
            break
        wait(WAIT_SECONDS * attempt)
    else:  # every earlier try lost the lock: the last one's answer stands
        done = run(command, capture_output=True, text=True, check=False)
    if done.returncode == 0:
        return ""
    return done.stderr.strip() or f"git fetch exited {done.returncode}"


def fetch_main_or_raise(error: type[Exception], what: str) -> None:
    """Run :func:`fetch_main`, and raise ``error`` with git's last line when it fails.

    Args:
        error: The caller's error type, such as ``LoopError`` or ``ClickException``.
        what: The message's start, before git's last line.

    Raises:
        error: When the fetch fails after its tries.

    Examples:
        >>> from openinterpretability.loops import git_fetch
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(git_fetch, "fetch_main", lambda: "fatal: no such remote")
        >>> fetch_main_or_raise(RuntimeError, "fetch")
        Traceback (most recent call last):
        RuntimeError: fetch: fatal: no such remote
    """
    if failure := fetch_main():
        raise error(f"{what}: {failure.splitlines()[-1]}")

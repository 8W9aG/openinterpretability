"""``git push``, tried again when GitHub fails it for a reason of its own (#10324).

GitHub sometimes refuses a push with ``! [remote rejected] <ref> -> <ref> (failed)``, a 5xx
or a dropped connection. The same push works a moment later. The loop pushes a claim and,
after a long experiment, its records; a failed result push lost a finished experiment.
So :func:`retried` tries such a push again. Any other failure, such as a non-fast-forward
or a hook that declines the push, is returned at once.
"""

from __future__ import annotations

import re
import sys
import time

# GitHub's own failures: its refusal with no reason, a server error, or a dropped connection.
TRANSIENT = re.compile(
    r"\[remote rejected\].*\(failed\)|Internal Server Error|returned error: 5\d\d|"
    r"unexpected disconnect|remote end hung up|Connection reset|early EOF"
)
TRIES = 3  # with waits of 10 and 20 s between them
WAIT_SECONDS = 10.0


def transient(args: list[str], done) -> bool:
    """Whether ``done`` is a ``git push`` that failed for one of GitHub's own reasons.

    Args:
        args: The command that ran.
        done: Its ``subprocess.CompletedProcess``, with text output.

    Returns:
        ``True`` for a failed push whose output names one of :data:`TRANSIENT`'s failures.

    >>> from types import SimpleNamespace
    >>> def failed(why):
    ...     line = f"! [remote rejected] a -> a ({why})"
    ...     return SimpleNamespace(returncode=1, stdout="", stderr=line)
    >>> transient(["git", "push"], failed("failed")), transient(["git", "fetch"], failed("failed"))
    (True, False)
    >>> transient(["git", "push"], failed("pre-receive hook declined"))
    False
    """
    if args[:2] != ["git", "push"] or done.returncode == 0:
        return False
    return TRANSIENT.search(f"{done.stdout}{done.stderr}") is not None


def retried(args: list[str], once, wait=None):
    """Run ``once()``, and run it again while it is a transient ``git push`` failure.

    Args:
        args: The command that ``once`` runs.
        once: Runs the command once and returns its ``subprocess.CompletedProcess``.
        wait: A stand-in for ``time.sleep``.

    Returns:
        The last run's ``CompletedProcess``.

    >>> from types import SimpleNamespace
    >>> runs = [SimpleNamespace(returncode=1, stdout="", stderr="Connection reset by peer"),
    ...         SimpleNamespace(returncode=0, stdout="", stderr="")]
    >>> waits = []
    >>> retried(["git", "push"], lambda: runs.pop(0), waits.append).returncode, waits
    GitHub failed the push; trying again in 10 s
    (0, [10.0])
    """
    wait = wait or time.sleep
    done = once()
    for attempt in range(1, TRIES):
        if not transient(args, done):
            break
        pause = WAIT_SECONDS * attempt
        sys.stdout.write(f"GitHub failed the push; trying again in {pause:g} s\n")
        wait(pause)
        done = once()
    return done

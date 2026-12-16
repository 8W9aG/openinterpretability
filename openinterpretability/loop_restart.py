"""Restart ``open-interpretability loop`` when the installed packages change under it (#13535).

The loop is one long process, and it imports model code lazily. An upgrade of the virtual
environment while the loop runs leaves the old modules in memory. The modules that the
process imports later come from the new files, so two library versions mix.
On 2026-12-15 this made every new-architecture scan fail with ``create_causal_mask() got an
unexpected keyword argument 'cache'``. The loop records the installed versions at its start,
compares them before each draw, and starts the same command again when they differ.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from importlib import metadata

DONE_ENV = "OPENINTERPRETABILITY_LOOP_DONE"  # experiments finished before the restart


def installed() -> frozenset[tuple[str, str]]:
    """Find the installed distributions.

    Returns:
        The ``(name, version)`` pair of each one, with the name in lower case.

    >>> all(name == name.lower() for name, _ in installed())
    True
    """
    return frozenset(
        (dist.metadata["Name"].lower(), dist.version)
        for dist in metadata.distributions()
        if dist.metadata["Name"]  # a broken install can have no name
    )


def changed(before: frozenset, after: frozenset) -> list[str]:
    """Find the packages that differ between two lists from :func:`installed`.

    Args:
        before: The pairs from :func:`installed` at the loop's start.
        after: The pairs from :func:`installed` now.

    Returns:
        The sorted names whose version changed, or that were added or removed.

    >>> changed(frozenset({("torch", "2.9"), ("tqdm", "4")}), frozenset({("torch", "3.0")}))
    ['torch', 'tqdm']
    """
    return sorted({name for name, _ in before ^ after})


def done_before() -> int:
    """Read the count that :func:`reexec` left, and remove it from the environment.

    Returns:
        The experiments that the process before the restart finished, or 0.

    >>> os.environ[DONE_ENV] = "3"
    >>> done_before(), done_before()
    (3, 0)
    """
    return int(os.environ.pop(DONE_ENV, "0") or 0)


@dataclass
class Watch:
    """The installed packages at the loop's start, and whether the loop must start again.

    ``run_loop`` sets it as ``loop.watch``. A loop with no ``watch`` attribute does no check.
    """

    versions: frozenset = field(default_factory=lambda: installed())  # looked up at each call
    restart: bool = False

    def due(self) -> bool:
        """Compare the installed packages with ``versions``, and print the change once.

        Returns:
            True when the packages changed since the start, so the loop must start again.

        >>> Watch(installed()).due()
        False
        """
        if not self.restart and (names := changed(self.versions, installed())):
            print(f"Restarting: installed packages changed ({', '.join(names)}).", flush=True)
            self.restart = True
        return self.restart


def restart_if_due(loop) -> None:
    """Run the command again when the loop stopped for a package change.

    Args:
        loop: The finished :class:`~openinterpretability.experiment_loop.Loop`.

    >>> from types import SimpleNamespace
    >>> restart_if_due(SimpleNamespace(watch=Watch(frozenset()), done=1))  # not due: no restart
    """
    if (watch := getattr(loop, "watch", None)) is not None and watch.restart:
        reexec(loop.done)


def reexec(done: int) -> None:
    """Replace this process with the same command, and carry ``done`` over.

    ``sys.orig_argv`` keeps the ``python -m`` and console-script forms of the command.

    Args:
        done: Experiments finished so far, so that ``--max N`` still holds.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    os.environ[DONE_ENV] = str(done)
    os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])  # noqa: S606 (this command)

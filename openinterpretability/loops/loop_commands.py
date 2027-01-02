"""Run the loop's commands: git and gh in a subprocess, ``open-interpretability`` in this one.

:mod:`openinterpretability.loops.experiment_loop` calls them and exports every name here.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys

from openinterpretability.loops.experiment_loop_helpers import _run_cli_with_oom_retry
from openinterpretability.loops.loop_types import LoopError
from openinterpretability.loops.push_retry import retried


def sh(args: list[str], check: bool = True, timeout: float | None = None) -> str:
    """Run ``args`` in the current directory and return its stdout; echo both streams.

    Args:
        args: Command and arguments to execute.
        check: When True, raise :class:`LoopError` on a non-zero exit code.
        timeout: Optional timeout in seconds before raising :class:`LoopError`.

    Returns:
        The stdout, without the white space at its ends.

    Raises:
        LoopError: The command failed or timed out.

    Examples:
        >>> sh(["echo", "hi"])
        $ echo hi
        hi
        'hi'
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

    Raises:
        LoopError: The command exited with an error.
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

"""Private lease, retry, and MPS probe helpers for :mod:`openinterpretability.harness.devices`."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import suppress
from pathlib import Path

# Set by the retry after an MPS failure: every model of the command loads on this device.
FORCE_ENV = "OPENINTERPRETABILITY_DEVICE_FORCE"
BATCH_SCALE_ENV = "OPENINTERPRETABILITY_BATCH_SCALE"
"""Divides the scan's and the attribution's batch sizes: set by a retry after a GPU ran
out of memory (issue #3971)."""
SMALLER_BATCHES = 4
# The longest the first operation on MPS may take before the process uses the CPU.
START_ENV = "OPENINTERPRETABILITY_MPS_START_SECONDS"
DEFAULT_START_SECONDS = 120.0


def _drop(lease: Path) -> None:
    """Remove a process lease file, ignoring filesystem errors.

    Args:
        lease: Path to the lease file to delete.
    """
    with suppress(OSError):
        lease.unlink()


def _running(pid: int) -> bool:
    """Return whether a process with ``pid`` exists on this host.

    Args:
        pid: Operating-system process identifier to test.
    """
    try:
        # Signal 0 only tests the pid. A mutant's real signal would hit a live process.
        os.kill(pid, 0)  # pragma: no mutate
    except ProcessLookupError:
        return False
    except PermissionError:  # it runs, as another user
        return True
    return True


def _exec_smaller_batches(gpu: str) -> None:
    """Re-execute this command on ``gpu`` with smaller batch sizes.

    Args:
        gpu: GPU label (such as ``CUDA``) shown in the status message.
    """
    print(
        f"The GPU ({gpu}) ran out of memory. Running the command again on the GPU, "
        f"with batches {SMALLER_BATCHES} times smaller.",
        file=sys.stderr,
    )
    sys.stderr.flush()
    sys.stdout.flush()
    env = {**os.environ, BATCH_SCALE_ENV: str(SMALLER_BATCHES)}
    os.execve(sys.executable, sys.orig_argv, env)  # noqa: S606


def _exec_rerun_on_cpu(exc: BaseException, gpu: str) -> None:
    """Re-execute this command from the start with every model forced onto the CPU.

    Args:
        exc: Failure that triggered the CPU fallback.
        gpu: GPU label (such as ``MPS`` or ``CUDA``) shown in the notice.
    """
    first = str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__
    print(
        f"The GPU ({gpu}) failed ({first}). Running the command again on the CPU. For a "
        "model above about 1B parameters that can take hours. Progress lines follow.",
        file=sys.stderr,
    )
    sys.stderr.flush()
    sys.stdout.flush()
    # The same command line that started this process, so nothing new runs.
    env = {k: v for k, v in os.environ.items() if k != BATCH_SCALE_ENV}
    os.execve(sys.executable, sys.orig_argv, {**env, FORCE_ENV: "cpu"})  # noqa: S606


def _probe_mps(seconds: float) -> str | None:
    """Run a tiny MPS operation on a daemon thread and return any failure reason.

    Args:
        seconds: Maximum time to wait for the MPS startup check before falling back.
    """
    done, failed = threading.Event(), []

    def probe() -> None:
        """Execute and synchronize one tiny MPS tensor operation."""
        try:
            import torch

            torch.ones(1024, device="mps").mul(2).cpu()
            torch.mps.synchronize()
        except Exception as exc:  # a GPU that fails at once can't be used
            failed.append(exc)
        finally:
            done.set()

    threading.Thread(target=probe, daemon=True, name="mps-start").start()
    if not done.wait(timeout=seconds):
        return f"the GPU (MPS) didn't start in {seconds:g} s (${START_ENV})"
    if failed:
        return f"the GPU (MPS) failed at once ({type(failed[0]).__name__}: {failed[0]})"
    return None

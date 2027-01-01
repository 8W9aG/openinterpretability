"""What a retry after a GPU failure set, and whether a failure is out of memory.

:mod:`openinterpretability.harness.runtime.devices` retries a command and exports every name here.
"""

from __future__ import annotations

import os

from openinterpretability.harness.runtime.device_helpers import BATCH_SCALE_ENV, FORCE_ENV


def forced() -> str | None:
    """The device that a retry after a GPU failure set, or None.

    Returns:
        The device, or ``None``.

    Examples:
        >>> getfixture("monkeypatch").setenv(FORCE_ENV, "cpu")
        >>> forced()
        'cpu'
    """
    return os.environ.get(FORCE_ENV) or None


def batch_scale() -> int:
    """How much smaller batches are in this process: 1, or more after a GPU ran out of memory.

    Returns:
        The divisor.

    Examples:
        >>> getfixture("monkeypatch").setenv(BATCH_SCALE_ENV, "4")
        >>> batch_scale()
        4
    """
    try:
        return max(1, int(os.environ.get(BATCH_SCALE_ENV) or 1))
    except ValueError:
        return 1


def out_of_memory(exc: BaseException) -> bool:
    """Return whether an exception in ``exc``'s chain reports an out-of-memory error.

    Args:
        exc: Top-level exception whose cause and context chain to inspect.

    Returns:
        Whether one does.

    Examples:
        >>> out_of_memory(RuntimeError("CUDA out of memory"))
        True
        >>> out_of_memory(ValueError("no such layer"))
        False
    """
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
            return True
        exc = exc.__cause__ or exc.__context__
    return False

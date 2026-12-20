"""Keep loaded models across commands that run in one process (``open-interpretability loop``).

Each ``open-interpretability`` command loads its model afresh, which is right for one command
per process. ``open-interpretability loop`` runs many commands in one process, so it turns this
cache on. Then each experiment on a model after the first skips the load. The cache is off by
default.
"""

from __future__ import annotations

import contextlib
import functools
import gc
from collections.abc import Iterator

_GPU_DEVICES = frozenset({"cuda", "mps"})

_runners: dict[tuple, object] | None = None  # None: the cache is off


def keep() -> None:
    """Turn the cache on for the rest of this process.

    Examples:
        >>> from openinterpretability import runner_cache
        >>> getfixture("monkeypatch").setattr(runner_cache, "_runners", None)
        >>> keep()
        >>> isinstance(runner_cache._runners, dict)
        True
    """
    global _runners
    if _runners is None:
        _runners = {}


@contextlib.contextmanager
def kept() -> Iterator[None]:
    """Turn the cache on for the ``with`` block, then set it back as it was.

    ``explain --patch`` patches the model that it loads, and then its analysis loads the
    model again. With the cache on, the second load gives the patched model, not a fresh,
    unpatched one (#13533). A cache that was off drops its runners at the end of the block.

    Yields:
        None, while the cache is on.

    Examples:
        >>> load = cached(lambda name: object())
        >>> with kept():
        ...     load("m") is load("m")
        True
    """
    global _runners
    was = _runners
    keep()
    try:
        yield
    finally:
        _runners = was


def release_gpu_memory() -> None:
    """Collect dropped tensors and empty unused CUDA and MPS allocator caches.

    Examples:
        >>> import torch, weakref
        >>> patch = getfixture("monkeypatch")
        >>> patch.setattr(torch.cuda, "is_available", lambda: False)
        >>> patch.setattr(torch.backends.mps, "is_available", lambda: False)
        >>> class Runner: pass
        >>> runner = Runner()
        >>> runner.model = runner  # a cycle, which only the collector frees
        >>> dropped = weakref.ref(runner)
        >>> del runner
        >>> release_gpu_memory()
        >>> dropped() is None
        True
    """
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def _is_gpu_runner(runner: object) -> bool:
    """Return whether ``runner`` holds weights on a CUDA or MPS GPU.

    Args:
        runner: Cached runner returned by a wrapped loader.
    """
    device = getattr(runner, "device", None)
    return device is not None and str(device).partition(":")[0] in _GPU_DEVICES


def _evict_gpu_runners() -> None:
    """Drop every GPU-resident runner from the cache and release GPU allocator memory."""
    if not _runners:
        return
    stale = [key for key, runner in _runners.items() if _is_gpu_runner(runner)]
    if not stale:
        return
    for key in stale:
        del _runners[key]
    release_gpu_memory()


def cached(load):
    """Wrap ``load`` so that, while the cache is on, equal arguments return one runner.

    Evicts previously cached GPU runners before loading a new key (#13485), so at most one
    model stays resident in GPU VRAM.

    Args:
        load: Callable that loads a model runner.

    Returns:
        A wrapped loader that reuses runners by call arguments while the cache is on.

    Examples:
        >>> from openinterpretability import runner_cache
        >>> getfixture("monkeypatch").setattr(runner_cache, "_runners", {})
        >>> calls = []
        >>> load = cached(lambda name: calls.append(name) or f"runner:{name}")
        >>> (load("gpt2"), load("gpt2"), len(calls))
        ('runner:gpt2', 'runner:gpt2', 1)
    """

    @functools.wraps(load)
    def wrapper(*args, **kwargs):
        """Return a cached runner for the call arguments when the cache is on.

        Args:
            *args: Positional arguments for ``load``.
            **kwargs: Keyword arguments for ``load``.
        """
        if _runners is None:
            return load(*args, **kwargs)
        key = (args, tuple(sorted(kwargs.items())))
        if key not in _runners:
            # Free old GPU weights before planning or allocating the next model (#13485).
            _evict_gpu_runners()
            _runners[key] = load(*args, **kwargs)
        return _runners[key]

    return wrapper

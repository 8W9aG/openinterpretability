"""Run independent forward passes layer by layer over a streamed model.

A streamed model (``--memory stream``, :mod:`openinterpretability.harness.runtime.memory`) reads
each
decoder layer from disk on every pass. The review makes hundreds of passes, one after
another, so it reads every layer hundreds of times. :func:`map_layer_major` runs the
items of a loop at once, each in its own thread. It runs each layer once for all the
passes that wait for it:

1. Each thread runs the model's own forward, so each pass computes what it computes
   alone. Only the order of the passes changes.
2. Every thread waits at a layer or has finished. Then the scheduler loads the next
   layer that a thread waits at, in the order of the layers, and lets those threads run
   it. It then frees the layer and loads the next one. So the layers are read in sweeps
   from the first to the last, and a sweep serves every waiting pass.
3. While the threads run, a hook is applied only in the thread that registered it.
   The harness's hooks stay where they are, on modules that every thread shares.

A model that isn't streamed runs the loop as before, one item after another.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, TypeVar

import torch
from torch import nn

from openinterpretability.harness.runtime.memory import is_streamed, shared_by, stream_rows

T = TypeVar("T")
R = TypeVar("R")

# The most passes that run at once. Each holds its own activations.
MAX_WORKERS = 32

# The prompt length that :func:`workers_for` plans each pass's memory with.
PLANNED_TOKENS = 256

_active = False  # a layer-major loop is running: a loop inside it runs in order


class LayerScheduler:
    """Lets threads through the streamed layers in sweeps, one loaded layer at a time.

    Args:
        layers: Decoder layer modules managed across worker threads.
    """

    def __init__(self, layers: Sequence[nn.Module]) -> None:
        self.layers = list(layers)
        self.streamed = [
            [m for m in layer.modules() if getattr(getattr(m, "_hf_hook", None), "offload", None)]
            for layer in self.layers
        ]
        self.cond = threading.Condition()
        self.running = 0  # threads outside the scheduler's waits
        self.inside = 0  # threads inside the loaded layer
        self.waiting: dict[int, int] = {}  # thread id -> the layer it waits at
        self.loaded: int | None = None
        self.loads = 0  # layers read from disk, for tests and reports
        self.failed: BaseException | None = None  # a layer load raised this (#13295)

    def start(self) -> None:
        """A worker thread starts.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> scheduler.running
            1
        """
        with self.cond:
            self.running += 1

    def finish(self) -> None:
        """A worker thread ends, normally or with an exception.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> scheduler.finish()
            >>> scheduler.running
            0
        """
        with self.cond:
            self.running -= 1
            self._advance_if_idle()
            self.cond.notify_all()

    def enter(self, layer: int) -> None:
        """Block until ``layer`` is loaded for this thread's pass.

        Args:
            layer: Zero-based layer index that the calling thread wants to enter.

        Raises:
            self.failed: The error of a layer load that failed, in this thread or in
                another one. The thread's counts are put back first, so that the other
                threads go on.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> scheduler.enter(0)
            >>> scheduler.loaded, scheduler.inside
            (0, 1)
        """
        me = threading.get_ident()
        with self.cond:
            self.running -= 1
            self.waiting[me] = layer
            self._advance_if_idle()
            self.cond.notify_all()
            while self.failed is None and (self.loaded != layer or me not in self.waiting):
                self.cond.wait()
            del self.waiting[me]
            self.running += 1
            if self.failed is not None:
                raise self.failed
            self.inside += 1

    def leave(self, layer: int) -> None:  # noqa: ARG002
        """This thread's pass has run ``layer``, or stopped in it.

        Args:
            layer: Zero-based layer index matching :meth:`enter`.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> scheduler.enter(0)
            >>> scheduler.leave(0)
            >>> scheduler.inside
            0
        """
        # ``layer`` matches enter(layer), so the hooks call both the same way.
        with self.cond:
            self.inside -= 1

    def _advance_if_idle(self) -> None:
        """Load the next waiting layer in sweep order once no thread runs outside waits."""
        # Called with the lock held. Only when no thread can still reach the loaded layer.
        if self.failed is not None or self.running or self.inside or not self.waiting:
            return
        targets = set(self.waiting.values())
        if self.loaded in targets:
            return  # its waiters are being let through
        after = [
            layer
            for layer in targets
            if self.loaded is None or layer > self.loaded  # pragma: no mutate, equivalent
        ]  # ``>=`` is the same: self.loaded is not in targets
        try:
            self._load(min(after) if after else min(targets))
        except BaseException as exc:
            # Don't raise here. The caller can be finish(), and the other threads would
            # wait for a load that never comes. enter() raises it in each thread (#13295).
            self.failed = exc

    def _load(self, layer: int) -> None:
        """Bring ``layer``'s offloaded submodules into memory and hold them loaded.

        If a read raises, the modules of ``layer`` that it read are released first, and
        no layer stays loaded.

        Args:
            layer: Zero-based layer index to load from disk.
        """
        if self.loaded is not None:
            self._release(self.loaded)
            self.loaded = None
        read: list[nn.Module] = []
        try:
            for module in self.streamed[layer]:
                read.append(module)  # before the read: a failed read can leave some weights
                module._hf_hook.pre_forward(module)  # reads the weights, as each pass did
                module._hf_hook.offload = False  # so a pass doesn't read or free them again
        except BaseException:
            self._release_modules(read)
            raise
        self.loaded = layer
        self.loads += 1

    def _release(self, layer: int) -> None:
        """Re-enable offloading on ``layer`` and release its weights from memory.

        Args:
            layer: Zero-based layer index to offload.
        """
        self._release_modules(self.streamed[layer])

    @staticmethod
    def _release_modules(modules: Sequence[nn.Module]) -> None:
        """Re-enable offloading on ``modules`` and release their weights from memory.

        Args:
            modules: Streamed submodules whose weights to free.
        """
        for module in modules:
            module._hf_hook.offload = True
            module._hf_hook.post_forward(module, None)  # frees the weights

    def close(self) -> None:
        """Free the layer that is still loaded.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> scheduler.enter(0)
            >>> scheduler.close()
            >>> scheduler.loaded is None
            True
        """
        if self.loaded is not None:
            self._release(self.loaded)
            self.loaded = None

    @contextmanager
    def installed(self) -> Iterator[None]:
        """Route every pass through :meth:`enter` and :meth:`leave` at each layer.

        Yields:
            Nothing, while the layers' ``forward`` methods are wrapped.

        Examples:
            >>> scheduler = LayerScheduler([nn.Identity()])
            >>> scheduler.start()
            >>> with scheduler.installed():
            ...     _ = scheduler.layers[0](torch.zeros(1))
            >>> scheduler.loads
            1
        """
        originals = [layer.forward for layer in self.layers]

        def through(index: int, forward: Callable) -> Callable:
            """Wrap one layer's ``forward`` method with scheduler entry and exit.

            Args:
                index: Zero-based index of the wrapped layer.
                forward: Original bound ``forward`` callable of the layer.
            """

            def run(*args, **kwargs):
                """Wait for ``index`` to load, run ``forward``, and always leave the layer.

                Args:
                    *args: Positional arguments forwarded to the layer.
                    **kwargs: Keyword arguments forwarded to the layer.
                """
                self.enter(index)
                try:
                    return forward(*args, **kwargs)
                finally:
                    self.leave(index)

            return run

        for index, (layer, forward) in enumerate(zip(self.layers, originals, strict=True)):
            layer.forward = through(index, forward)
        try:
            with _hooks_per_thread():
                yield
        finally:
            # Restore every original forward and free the last loaded layer even on error.
            for layer, forward in zip(self.layers, originals, strict=True):
                layer.forward = forward
            self.close()


def _thread_owned(fn: Callable) -> Callable:
    """Wrap ``fn`` so it executes only on the thread that registered it.

    Args:
        fn: Hook callback registered by the current worker thread.
    """
    owner = threading.get_ident()

    def hook(*args, **kwargs):
        """Invoke ``fn`` only when the active thread matches the registering thread.

        Args:
            *args: Positional hook arguments supplied by PyTorch.
            **kwargs: Keyword hook arguments supplied by PyTorch.
        """
        return fn(*args, **kwargs) if threading.get_ident() == owner else None

    return hook


@contextmanager
def _hooks_per_thread() -> Iterator[None]:
    """While it is open, a forward hook registered in a thread is applied only in it."""
    register_hook, register_pre_hook = (
        nn.Module.register_forward_hook,
        nn.Module.register_forward_pre_hook,
    )

    def forward_hook(module, hook, *args, **kwargs):
        """Register a thread-scoped forward hook on ``module``.

        Args:
            module: PyTorch module receiving the forward hook.
            hook: Forward hook callback to bind to the calling thread.
            *args: Extra positional arguments forwarded to PyTorch's registrar.
            **kwargs: Extra keyword arguments forwarded to PyTorch's registrar.
        """
        return register_hook(module, _thread_owned(hook), *args, **kwargs)

    def forward_pre_hook(module, hook, *args, **kwargs):
        """Register a thread-scoped forward pre-hook on ``module``.

        Args:
            module: PyTorch module receiving the forward pre-hook.
            hook: Forward pre-hook callback to bind to the calling thread.
            *args: Extra positional arguments forwarded to PyTorch's registrar.
            **kwargs: Extra keyword arguments forwarded to PyTorch's registrar.
        """
        return register_pre_hook(module, _thread_owned(hook), *args, **kwargs)

    # Patch class-wide for the block so hooks registered on shared modules stay thread-local.
    nn.Module.register_forward_hook = forward_hook
    nn.Module.register_forward_pre_hook = forward_pre_hook
    try:
        yield
    finally:
        nn.Module.register_forward_hook = register_hook
        nn.Module.register_forward_pre_hook = register_pre_hook


@contextmanager
def _locked(obj: Any, name: str) -> Iterator[None]:
    """Let one thread at a time call ``obj.name``: a fast tokenizer isn't thread-safe.

    Args:
        obj: Object holding the method to serialize across threads.
        name: Attribute name of the method on ``obj``.
    """
    own = vars(obj).get(name)  # an attribute set on the instance, to put back after
    method, lock = getattr(obj, name), threading.Lock()

    def call(*args, **kwargs):
        """Invoke ``method`` while holding the per-method thread lock.

        Args:
            *args: Positional arguments forwarded to ``method``.
            **kwargs: Keyword arguments forwarded to ``method``.
        """
        with lock:
            return method(*args, **kwargs)

    setattr(obj, name, call)
    try:
        yield
    finally:
        if own is None:
            delattr(obj, name)
        else:
            setattr(obj, name, own)


def workers_for(runner, n_items: int, tokens: int, logits: bool) -> int:
    """How many passes run at once: as many as a quarter of the planned memory holds.

    Each pass is planned at ``tokens`` tokens, with its logits if ``logits``.

    Args:
        runner: Active model hook runner.
        n_items: Total work items waiting to run.
        tokens: Planned token length of each item's largest forward pass.
        logits: Whether each pass materializes full vocabulary logits.

    Returns:
        The number of passes, at least 1.
    """
    rows = stream_rows(runner, tokens, 1, logits=logits)
    return max(1, min(n_items, MAX_WORKERS, rows))


def prompt_tokens(runner, texts: Sequence[str]) -> int:
    """The token count of the longest of ``texts``: what a pass over one of them holds.

    Args:
        runner: Active model hook runner used to encode each text.
        texts: Prompt strings whose maximum encoded token count to compute.

    Returns:
        The count, or 1 with no texts.

    Examples:
        >>> from types import SimpleNamespace
        >>> encode = lambda texts: {"input_ids": torch.zeros(1, len(texts[0].split()))}
        >>> prompt_tokens(SimpleNamespace(encode=encode), ["a b c", "d"])
        3
    """
    return max((runner.encode([t])["input_ids"].shape[1] for t in texts), default=1)


def map_layer_major(
    runner,
    fn: Callable[[T], R],
    items: Sequence[T],
    *,
    tokens: int = PLANNED_TOKENS,
    logits: bool = True,
) -> list[R]:
    """``[fn(item) for item in items]``, run layer-major when ``runner``'s model streams.

    ``tokens`` and ``logits`` describe the largest pass an item makes, so that the
    passes that run at once fit in the planned memory (:func:`workers_for`). ``fn`` must
    not change state that another item reads. The results are in the order of
    ``items``. The first exception raised by an item is raised again.

    Args:
        runner: Active model hook runner.
        fn: Per-item callable executed across worker threads when streamed.
        items: Sequence of inputs passed to ``fn``.
        tokens: Planned maximum token count of a pass inside ``fn``.
        logits: Whether passes inside ``fn`` compute full vocabulary logits.

    Returns:
        The results.

    Examples:
        One item runs directly:

        >>> map_layer_major(None, len, ["abc"])
        [3]
    """
    global _active
    items = list(items)
    if len(items) < 2 or _active or not is_streamed(runner.model):
        return [fn(item) for item in items]  # a loop inside a running one runs in order
    n_workers = workers_for(runner, len(items), tokens, logits)
    scheduler = LayerScheduler(runner.layers)
    _active = True
    try:
        with scheduler.installed(), _locked(runner, "encode"), shared_by(n_workers):
            results = _run_workers(scheduler, fn, items, n_workers)
    finally:
        _active = False
    runner.layer_loads = getattr(runner, "layer_loads", 0) + scheduler.loads
    return results


def _run_workers(scheduler: LayerScheduler, fn: Callable, items: list, n_workers: int) -> list:
    """Run ``fn`` over ``items`` in ``n_workers`` threads; raise the first exception again.

    Args:
        scheduler: Layer scheduler coordinating streamed layer sweeps across threads.
        fn: Per-item callable to apply to each element of ``items``.
        items: Materialized list of inputs to process.
        n_workers: Number of worker threads to spawn.
    """
    results: list[Any] = [None] * len(items)
    errors: list[BaseException] = []
    queue = iter(range(len(items)))
    lock = threading.Lock()
    grad = torch.is_grad_enabled()  # grad mode is per thread: carry the caller's over

    def work() -> None:
        """Pull indices from ``queue``, evaluate ``fn``, and signal ``scheduler.finish``."""
        torch.set_grad_enabled(grad)
        try:
            while not errors:
                with lock:
                    index = next(queue, None)
                if index is None:
                    return
                results[index] = fn(items[index])
        except BaseException as exc:  # raised again in the calling thread
            errors.append(exc)
        finally:
            scheduler.finish()

    threads = [threading.Thread(target=work) for _ in range(n_workers)]
    # Count every worker before any starts. A worker counted only as it starts can reach a
    # layer while the others are still uncounted. The scheduler then loads that layer for
    # it alone, and the others need sweeps of their own (#4335).
    for _ in threads:
        scheduler.start()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results

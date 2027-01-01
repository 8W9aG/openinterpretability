"""The parts of ``harness.layer_major`` that a streamed model leaves out."""

import threading
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from openinterpretability.harness.runtime.layer_major import (
    LayerScheduler,
    _hooks_per_thread,
    _locked,
)


def test_installing_and_closing_with_no_pass_loads_nothing_and_restores_forward():
    layer = nn.Linear(2, 2)
    forward = layer.forward
    scheduler = LayerScheduler([layer])
    with scheduler.installed():
        assert layer.forward is not forward
    assert layer.forward == forward
    assert scheduler.loaded is None and scheduler.loads == 0
    scheduler.close()  # closing again with nothing loaded does nothing
    assert scheduler.loaded is None


def test_a_pre_hook_runs_only_in_the_thread_that_registered_it():
    layer = nn.Linear(2, 2)
    calls = []
    register = nn.Module.register_forward_pre_hook
    with _hooks_per_thread():
        handle = layer.register_forward_pre_hook(lambda mod, args: calls.append("hook"))
        worker = threading.Thread(target=layer, args=(torch.zeros(1, 2),))
        worker.start()
        worker.join()
        assert calls == []
        layer(torch.zeros(1, 2))
        assert calls == ["hook"]
    handle.remove()
    assert nn.Module.register_forward_pre_hook is register


def test_a_locked_attribute_set_on_the_instance_is_put_back():
    def encode(text):
        return [len(text)]

    tokenizer = SimpleNamespace(encode=encode)
    with _locked(tokenizer, "encode"):
        assert tokenizer.encode is not encode
        assert tokenizer.encode("abc") == [3]
    assert tokenizer.encode is encode


def test_a_forward_hook_runs_only_in_the_thread_that_registered_it():
    layer = nn.Linear(2, 2)
    calls = []
    register = nn.Module.register_forward_hook
    with _hooks_per_thread():
        handle = layer.register_forward_hook(lambda mod, args, out: calls.append("hook"))
        worker = threading.Thread(target=layer, args=(torch.zeros(1, 2),))
        worker.start()
        worker.join()
        assert calls == []
        layer(torch.zeros(1, 2))
        assert calls == ["hook"]
    handle.remove()
    assert nn.Module.register_forward_hook is register


def _bounded(fn, seconds: float = 1.0):
    """Run ``fn`` in a daemon thread so a deadlocked scheduler fails fast."""
    out: list = []
    err: list[BaseException] = []

    def run():
        try:
            out.append(fn())
        except BaseException as exc:
            err.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError(f"deadlocked after {seconds}s")
    if err:
        raise err[0]
    return out[0]


def test_a_pass_that_enters_the_loaded_layer_again_does_not_reload_it():
    def run():
        scheduler = LayerScheduler([nn.Linear(2, 2), nn.Linear(2, 2)])
        scheduler.start()
        scheduler.enter(0)
        scheduler.leave(0)
        scheduler.enter(0)  # layer 0 is still loaded, so this pass goes straight in
        assert (scheduler.loaded, scheduler.loads, scheduler.inside) == (0, 1, 1)
        scheduler.leave(0)
        scheduler.finish()
        assert scheduler.waiting == {} and scheduler.running == 0

    _bounded(run)


def test_scheduler_advance_load_release_and_close_invariants():
    def fake_layer():
        layer = nn.Linear(2, 2)
        layer._hf_hook = SimpleNamespace(
            offload=True, pre_forward=lambda m: None, post_forward=lambda m, o: None
        )
        return layer

    l0, l1, l2 = fake_layer(), fake_layer(), fake_layer()
    scheduler = LayerScheduler([l0, l1, l2])

    # A running thread outside any layer prevents idle advance.
    scheduler.running = 1
    scheduler.waiting = {10: 0}
    scheduler._advance_if_idle()
    assert scheduler.loaded is None

    # Loading layer 0, then advancing forward from layer 1 to layer 2 (not wrapping to 0).
    scheduler.running = 0
    scheduler._load(0)
    assert l0._hf_hook.offload is False and scheduler.loads == 1
    scheduler._load(1)
    assert l0._hf_hook.offload is True and l1._hf_hook.offload is False
    assert scheduler.loads == 2
    scheduler.waiting = {10: 0, 20: 2}
    scheduler._advance_if_idle()
    assert scheduler.loaded == 2 and scheduler.loads == 3
    scheduler.close()
    assert l2._hf_hook.offload is True and scheduler.loaded is None


class _Hook:
    """A fake accelerate offload hook that records reads and frees, and can fail a read."""

    def __init__(self, log: list, name: str, fail: bool = False) -> None:
        self.offload, self.log, self.name, self.fail = True, log, name, fail

    def pre_forward(self, module):
        self.log.append(("read", self.name))
        if self.fail:
            raise RuntimeError(f"CUDA out of memory reading {self.name}")

    def post_forward(self, module, output):
        self.log.append(("free", self.name))


def _streamed_layer(log: list, name: str, fail: str | None = None) -> nn.Module:
    """A layer of two streamed linear modules ``<name>.a`` and ``<name>.b``."""
    layer = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
    for part, module in zip("ab", layer, strict=True):
        module._hf_hook = _Hook(log, f"{name}.{part}", fail == part)
    return layer


def test_a_load_that_fails_frees_what_it_read_and_leaves_no_layer_loaded():
    log: list = []
    scheduler = LayerScheduler([_streamed_layer(log, "0"), _streamed_layer(log, "1", fail="b")])
    scheduler._load(0)
    log.clear()
    with pytest.raises(RuntimeError, match="reading 1.b"):
        scheduler._load(1)
    # Layer 0 is freed, then layer 1's two reads (the second fails) are freed too.
    assert log == [("free", "0.a"), ("free", "0.b"), ("read", "1.a"), ("read", "1.b"),
                   ("free", "1.a"), ("free", "1.b")]  # fmt: skip
    assert scheduler.loaded is None and scheduler.loads == 1
    assert all(m._hf_hook.offload for layer in scheduler.streamed for m in layer)
    scheduler.close()  # nothing is loaded, so nothing is freed again
    assert len(log) == 6


def test_a_load_that_fails_in_finish_raises_in_the_waiting_thread():
    # The last running thread finishes, and its finish() loads the layer that another
    # thread waits at. That load fails: finish() must not raise, and the waiting thread
    # must raise the error, not wait forever (#13295).
    log: list = []
    scheduler = LayerScheduler([_streamed_layer(log, "0", fail="a")])
    scheduler.start()  # the thread that waits
    scheduler.start()  # the thread that finishes
    raised: list[BaseException] = []

    def waiter():
        try:
            scheduler.enter(0)
        except RuntimeError as exc:
            raised.append(exc)
        finally:
            scheduler.finish()

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    _bounded(lambda: _wait_for(lambda: scheduler.waiting))
    assert scheduler.loads == 0  # the other thread still runs, so nothing loaded yet
    scheduler.finish()  # does not raise
    thread.join(1.0)
    assert not thread.is_alive()
    assert [str(e) for e in raised] == ["CUDA out of memory reading 0.a"]
    assert scheduler.failed is raised[0]
    assert (scheduler.running, scheduler.inside, scheduler.waiting) == (0, 0, {})
    # A thread that comes after the failure raises it at once, with its counts put back.
    scheduler.start()
    with pytest.raises(RuntimeError, match="reading 0.a"):
        scheduler.enter(0)
    assert (scheduler.running, scheduler.inside, scheduler.waiting) == (1, 0, {})
    assert log == [("read", "0.a"), ("free", "0.a")]  # one read only: no retry


def test_no_load_while_a_pass_is_inside_the_layer_or_no_pass_waits():
    log: list = []
    scheduler = LayerScheduler([_streamed_layer(log, "0"), _streamed_layer(log, "1")])
    scheduler.inside, scheduler.waiting = 1, {10: 1}  # a pass still runs the loaded layer
    scheduler._advance_if_idle()
    assert scheduler.loaded is None and log == []
    scheduler.inside, scheduler.waiting = 0, {}  # no pass waits: nothing to load
    scheduler._advance_if_idle()
    assert (scheduler.loaded, scheduler.failed, log) == (None, None, [])


def _wait_for(condition) -> None:
    """Spin until ``condition()`` is true; :func:`_bounded` stops it if it never is."""
    while not condition():
        time.sleep(0.001)


def test_a_load_that_fails_makes_map_layer_major_raise_in_the_caller(monkeypatch):
    from contextlib import nullcontext

    from openinterpretability.harness.runtime import layer_major

    monkeypatch.setattr(layer_major, "workers_for", lambda *args: 3)
    monkeypatch.setattr(layer_major, "is_streamed", lambda model: True)
    monkeypatch.setattr(layer_major, "shared_by", lambda n: nullcontext())
    log: list = []
    layers = [_streamed_layer(log, "0"), _streamed_layer(log, "1", fail="a")]
    runner = SimpleNamespace(model=None, layers=layers, encode=lambda x: x)

    def fn(x):
        for layer in layers:
            layer(torch.zeros(1, 2))
        return x

    with pytest.raises(RuntimeError, match="reading 1.a"):
        _bounded(lambda: layer_major.map_layer_major(runner, fn, [1, 2, 3, 4, 5]))
    assert layer_major._active is False
    assert all(m._hf_hook.offload for layer in layers for m in layer)
    assert log.count(("read", "1.a")) == 1  # the scheduler did not try the read again


def test_workers_for_prompt_tokens_and_map_layer_major_boundaries(monkeypatch):
    from contextlib import nullcontext

    from openinterpretability.harness.runtime import layer_major

    seen = []

    def fake_stream_rows(runner, tokens, want, *, logits):
        seen.append((tokens, want, logits))
        return rows_value[0]

    monkeypatch.setattr(layer_major, "stream_rows", fake_stream_rows)
    rows_value = [0]
    assert layer_major.workers_for(None, 10, 64, True) == 1
    assert seen[-1] == (64, 1, True)
    rows_value[0] = 100
    assert layer_major.workers_for(None, 5, 64, False) == 5
    assert seen[-1] == (64, 1, False)
    assert layer_major.workers_for(None, 100, 64, True) == layer_major.MAX_WORKERS
    rows_value[0] = 4
    assert layer_major.workers_for(None, 10, 64, True) == 4

    assert layer_major.prompt_tokens(SimpleNamespace(encode=lambda ts: {}), []) == 1

    # Two items trigger layer-major, accumulate runner.layer_loads, and reset _active to False.
    worker_calls = []

    def fake_workers_for(runner, n_items, tokens, logits):
        worker_calls.append((n_items, tokens, logits))
        return 2

    monkeypatch.setattr(layer_major, "workers_for", fake_workers_for)
    monkeypatch.setattr(layer_major, "is_streamed", lambda model: True)
    monkeypatch.setattr(layer_major, "shared_by", lambda n: nullcontext())

    class DummyLayer(nn.Module):
        def forward(self, x):
            return x

    layer = DummyLayer()
    runner = SimpleNamespace(model=layer, layers=[layer], encode=lambda x: x)

    def fn(x):
        layer(x)
        return x * 2

    out1 = _bounded(lambda: layer_major.map_layer_major(runner, fn, [1, 2]))
    assert out1 == [2, 4]
    assert worker_calls == [(2, layer_major.PLANNED_TOKENS, True)]
    assert layer_major._active is False
    assert runner.layer_loads == 1

    out2 = _bounded(lambda: layer_major.map_layer_major(runner, fn, [3, 4]))
    assert out2 == [6, 8]
    assert runner.layer_loads == 2

"""The parts of ``harness.layer_major`` that a streamed model leaves out."""

import threading
from types import SimpleNamespace

import torch
from torch import nn

from openinterpretability.harness.layer_major import LayerScheduler, _hooks_per_thread, _locked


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


def test_workers_for_prompt_tokens_and_map_layer_major_boundaries(monkeypatch):
    from contextlib import nullcontext

    from openinterpretability.harness import layer_major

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

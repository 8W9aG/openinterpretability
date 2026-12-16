"""Runner cache keeps one GPU model at a time and frees allocator memory on eviction."""

from types import SimpleNamespace

import torch

from openinterpretability import runner_cache


def test_keeping_the_cache_again_keeps_the_loaded_runners(monkeypatch):
    loads = []
    load = runner_cache.cached(lambda model: loads.append(model) or object())
    monkeypatch.setattr(runner_cache, "_runners", None)
    runner_cache.keep()
    first = load("gpt2")
    runner_cache.keep()
    assert load("gpt2") is first
    assert loads == ["gpt2"]


def test_release_gpu_memory_collects_and_empties_only_available_caches(monkeypatch):
    events = []
    monkeypatch.setattr(runner_cache.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cuda"))
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: events.append("mps"))
    for cuda, mps in ((False, False), (True, False), (False, True), (True, True)):
        monkeypatch.setattr(torch.cuda, "is_available", lambda c=cuda: c)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda m=mps: m)
        runner_cache.release_gpu_memory()
    assert events == ["gc", "gc", "cuda", "gc", "mps", "gc", "cuda", "mps"]


def test_is_gpu_runner_detects_cuda_and_mps_devices():
    assert not runner_cache._is_gpu_runner(object())
    assert not runner_cache._is_gpu_runner(SimpleNamespace(device=None))
    assert not runner_cache._is_gpu_runner(SimpleNamespace(device=torch.device("cpu")))
    assert not runner_cache._is_gpu_runner(SimpleNamespace(device="cpu"))
    assert runner_cache._is_gpu_runner(SimpleNamespace(device=torch.device("cuda", 0)))
    assert runner_cache._is_gpu_runner(SimpleNamespace(device=torch.device("mps")))
    assert runner_cache._is_gpu_runner(SimpleNamespace(device="cuda:0"))
    assert runner_cache._is_gpu_runner(SimpleNamespace(device="cuda"))
    assert runner_cache._is_gpu_runner(SimpleNamespace(device="mps"))


def test_cached_evicts_gpu_runners_before_loading_a_different_model(monkeypatch):
    monkeypatch.setattr(runner_cache, "_runners", None)
    events = []
    monkeypatch.setattr(runner_cache, "release_gpu_memory", lambda: events.append("release"))

    def fake_load(model, device="cpu"):
        # Verify any previously cached GPU runner was evicted before loading the next model.
        events.append(("load", model, list(runner_cache._runners or ())))
        return SimpleNamespace(name=model, device=device)

    load = runner_cache.cached(fake_load)
    # Cache off: never caches or releases.
    assert load("m0", "cuda").name == "m0"
    assert events == [("load", "m0", [])]
    events.clear()

    runner_cache.keep()
    cpu_runner = load("cpu-a", torch.device("cpu"))
    gpu_first = load("gpu-a", torch.device("cuda", 0))
    assert load("gpu-a", torch.device("cuda", 0)) is gpu_first  # cache hit does not evict
    gpu_second = load("gpu-b", "mps")

    # CPU runner stays cached; gpu-a was evicted before gpu-b loaded.
    assert load("cpu-a", torch.device("cpu")) is cpu_runner
    assert gpu_second.name == "gpu-b"
    assert events == [
        ("load", "cpu-a", []),
        ("load", "gpu-a", [(("cpu-a", torch.device("cpu")), ())]),
        "release",
        ("load", "gpu-b", [(("cpu-a", torch.device("cpu")), ())]),
    ]

    # Reloading gpu-a evicts gpu-b and calls load again.
    gpu_first_again = load("gpu-a", torch.device("cuda", 0))
    assert gpu_first_again is not gpu_first
    assert events[-2:] == ["release", ("load", "gpu-a", [(("cpu-a", torch.device("cpu")), ())])]


def test_kept_turns_the_cache_on_for_the_block_and_back_as_it_was(monkeypatch):
    loads = []
    load = runner_cache.cached(lambda model: loads.append(model) or object())
    monkeypatch.setattr(runner_cache, "_runners", None)
    with runner_cache.kept():
        assert load("gpt2") is load("gpt2")
    assert runner_cache._runners is None and load("gpt2") is not load("gpt2")
    assert loads == ["gpt2"] * 3
    runner_cache.keep()
    first = load("gpt2")
    with runner_cache.kept():
        assert load("gpt2") is first  # a cache that was on keeps its runners
    assert load("gpt2") is first and len(loads) == 4

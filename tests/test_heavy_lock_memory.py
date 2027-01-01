"""The opt-in cap by memory for model loads and `make test` (core/heavy_lock.py, issue #3604)."""

import os
import sys
from pathlib import Path

import pytest
import torch

from openinterpretability.core import heavy_lock
from openinterpretability.core.legacy_names import cache_base
from openinterpretability.harness.runtime import devices, memory
from openinterpretability.harness.scanning import layer_cache
from tests import test_cli

local_gpt2 = test_cli.local_gpt2  # the fixture: a tiny GPT-2 in a local folder


@pytest.fixture
def cap(tmp_path, monkeypatch):
    """Memory mode on, with a lock file in ``tmp_path`` and no holder."""
    path = tmp_path / "heavy.lock"
    monkeypatch.setenv(heavy_lock.FILE_ENV, str(path))
    monkeypatch.setenv(heavy_lock.ENABLE_ENV, "memory")
    monkeypatch.delenv(heavy_lock.HELD_ENV, raising=False)
    monkeypatch.setattr(heavy_lock, "_held", None)
    return path


def frees(*values):
    """A ``free`` reader that returns ``values`` in turn, and fails when they run out.

    A wait that reads the free memory more often than the test expects then fails at once,
    and does not loop for ever.
    """
    left = list(values)

    def free():
        assert left, "read the free memory more often than expected"
        return left.pop(0)

    return free


@pytest.mark.parametrize(
    ("value", "on"), [("memory", True), ("MEMORY", True), ("1", False), ("", False)]
)
def test_memory_mode_is_its_own_value_and_not_the_lock(monkeypatch, value, on):
    monkeypatch.setenv(heavy_lock.ENABLE_ENV, value)
    assert heavy_lock.memory_cap() is on
    assert heavy_lock.enabled() is (value == "1")  # the exclusive lock stays off in memory mode


def test_a_job_that_fits_goes_ahead_with_no_wait(capsys):
    sleeps = []
    heavy_lock.wait_for_memory(100, 1000, frees(100), sleeps.append)
    assert sleeps == [] and capsys.readouterr().err == ""


def test_a_job_waits_until_it_fits_and_names_the_shortfall_once(capsys):
    sleeps = []
    heavy_lock.wait_for_memory(3 * 2**30, None, frees(2**30, 2**30, 3 * 2**30), sleeps.append)
    assert sleeps == [heavy_lock.POLL_SECONDS] * 2
    assert capsys.readouterr().err == (
        "Waiting for memory: the job needs 3.0 GiB, and 1.0 GiB is free "
        "(OPENINTERPRETABILITY_HEAVY_LOCK=memory).\n"
    )


def test_the_default_sleep_is_time_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(heavy_lock.time, "sleep", sleeps.append)
    heavy_lock.wait_for_memory(10, 10, frees(5, 10))
    assert sleeps == [heavy_lock.POLL_SECONDS]


@pytest.mark.parametrize(
    ("need", "total", "free"),
    [(None, 1000, 0), (100, 1000, None), (1001, 1000, 0)],
    ids=["need-unknown", "free-unknown", "need-over-total"],
)
def test_a_job_that_cannot_be_judged_or_would_wait_forever_goes_ahead(need, total, free):
    sleeps = []
    heavy_lock.wait_for_memory(need, total, frees(free), sleeps.append)
    assert sleeps == []


def test_a_job_that_fills_the_whole_device_still_waits_for_it():
    sleeps = []
    heavy_lock.wait_for_memory(1000, 1000, frees(999, 1000), sleeps.append)
    assert sleeps == [heavy_lock.POLL_SECONDS]


def test_the_slot_holds_the_lock_file_while_the_job_loads(cap):
    sleeps = []
    with heavy_lock.memory_slot(lambda: (10, 100), frees(5, 10), sleeps.append):
        assert cap.read_text() == f"process {os.getpid()}\n"
        assert os.environ[heavy_lock.HELD_ENV] == str(os.getpid())
    assert sleeps == [heavy_lock.POLL_SECONDS]
    assert heavy_lock.HELD_ENV not in os.environ  # released after the load


def test_the_slot_is_released_when_the_load_fails(cap):
    with pytest.raises(RuntimeError), heavy_lock.memory_slot(lambda: (1, 1), frees(1)):
        raise RuntimeError("load failed")
    assert heavy_lock.HELD_ENV not in os.environ


@pytest.mark.parametrize("mode", ["", "1"])
def test_outside_memory_mode_the_slot_does_nothing(cap, monkeypatch, mode):
    monkeypatch.setenv(heavy_lock.ENABLE_ENV, mode)

    def budget():
        raise AssertionError("read the budget")

    with heavy_lock.memory_slot(budget, frees(0)):
        assert not cap.exists()


def test_a_child_of_a_holder_skips_the_slot(cap, monkeypatch):
    monkeypatch.setenv(heavy_lock.HELD_ENV, "12345")
    with heavy_lock.memory_slot(lambda: (10, 10), frees(0)):
        assert not cap.exists()


def test_the_exclusive_lock_does_nothing_in_memory_mode(cap):
    with heavy_lock.heavy_job():
        assert not cap.exists()


def test_make_test_waits_for_its_fixed_need_and_its_children_skip(cap, monkeypatch):
    seen = []

    def wait(need, total, free, sleep=None):
        seen.append((need, total, free))

    monkeypatch.setattr(heavy_lock, "wait_for_memory", wait)
    held = f"os.environ.get({heavy_lock.HELD_ENV!r}) == str(os.getppid())"
    child = f"import os, sys; sys.exit(7 if {held} else 1)"
    assert heavy_lock.main([sys.executable, "-c", child]) == 7
    assert seen == [(heavy_lock.TEST_NEED_BYTES, None, heavy_lock.system_free_bytes)]
    assert heavy_lock.HELD_ENV not in os.environ


def test_system_free_bytes_reads_ram_and_swap_or_none(monkeypatch):
    import psutil

    class Mem:
        available, free = 3, 2

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Mem)
    monkeypatch.setattr(psutil, "swap_memory", lambda: Mem)
    assert heavy_lock.system_free_bytes() == 5
    monkeypatch.setattr(psutil, "swap_memory", lambda: (_ for _ in ()).throw(OSError("no swap")))
    assert heavy_lock.system_free_bytes() is None


def test_the_cpu_budget_is_ram_plus_swap(monkeypatch):
    import psutil

    class Mem:
        total, available, free = 8, 3, 2

    monkeypatch.delenv(memory.MEMORY_ENV, raising=False)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: Mem)
    monkeypatch.setattr(psutil, "swap_memory", lambda: Mem)
    assert memory.total_bytes("cpu") == 16
    assert memory.available_bytes("cpu") == 5
    monkeypatch.setattr(psutil, "swap_memory", lambda: (_ for _ in ()).throw(OSError("no swap")))
    assert memory.total_bytes("cpu") is None


def test_cuda_memory_reads_none_without_cuda(monkeypatch):
    monkeypatch.delenv(memory.MEMORY_ENV, raising=False)

    def no_cuda(_device):
        raise RuntimeError("no CUDA")

    monkeypatch.setattr(torch.cuda, "mem_get_info", no_cuda)
    assert memory.available_bytes("cuda") is None
    assert memory.total_bytes("cuda") is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _d: (3, 9))
    assert (memory.available_bytes("cuda"), memory.total_bytes("cuda")) == (3, 9)


def test_the_load_budget_is_the_streaming_need_and_the_total(monkeypatch):
    monkeypatch.setattr(memory, "total_bytes", lambda device: 99 if device == "cpu" else None)
    monkeypatch.setattr(memory, "_need", lambda *args: args)
    assert memory.load_budget("m", "auto", "r", "cpu") == (("m", "auto", "r", "cpu"), 99)


def test_the_need_is_weights_plus_margin_or_none(local_gpt2, tmp_path):
    import torch

    need = memory._need(local_gpt2, torch.float32, None, "cpu")
    assert need is not None and need > memory.WORKING_MARGIN_BYTES
    assert memory._need(str(tmp_path), torch.float32, None, "cpu") is None  # no config in it


def test_a_model_load_waits_in_its_slot(local_gpt2, cap, monkeypatch, capsys):
    from openinterpretability import cli as cli_module
    from openinterpretability import runner_cache

    # A runner cache left on by an earlier pytest run in this process would skip the load.
    monkeypatch.setattr(runner_cache, "_runners", None)
    sleeps = []
    monkeypatch.setattr(heavy_lock.time, "sleep", sleeps.append)
    monkeypatch.setattr(memory, "load_budget", lambda *a: (2**40, None))
    free = frees(0, 2**41, 2**41)  # the slot reads it twice, and the streaming decision once
    monkeypatch.setattr(memory, "available_bytes", lambda device=None: free())
    runner = cli_module._load_runner(local_gpt2, "cpu", "float32")
    assert runner.n_layers == 2 and sleeps == [heavy_lock.POLL_SECONDS]
    assert "Waiting for memory: the job needs 1024.0 GiB" in capsys.readouterr().err
    assert heavy_lock.HELD_ENV not in os.environ
    assert devices.choice() == "--device cpu"


def test_every_default_cache_root_is_the_same_from_any_checkout(tmp_path, monkeypatch):
    # Loops in different worktrees must share one scan cache, lease folder and lock (#3604).
    for env in ("XDG_CACHE_HOME", layer_cache.ENV, devices.LEASES_ENV, heavy_lock.FILE_ENV):
        monkeypatch.delenv(env, raising=False)

    def roots():
        found = cache_base(), layer_cache.default_root(), devices.lease_root()
        return (*found, heavy_lock.lock_file())

    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    monkeypatch.chdir(first)
    seen = roots()
    monkeypatch.chdir(second)
    assert roots() == seen
    assert all(Path(root).is_absolute() for root in seen)


def test_no_code_moves_the_hugging_face_cache():
    # Every checkout reads one weight cache only while nothing sets these (#3604).
    package = Path(__file__).resolve().parents[1] / "openinterpretability"
    names = ("HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")
    hits = [
        f"{path}: {name}"
        for path in package.rglob("*.py")
        for name in names
        if name in path.read_text(encoding="utf-8")
    ]
    assert hits == []

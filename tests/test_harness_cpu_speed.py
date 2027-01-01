"""Setting torch's thread count for this machine (``apply_cpu_threads``)."""

import torch

from openinterpretability.harness.runtime import cpu_speed


def test_a_new_thread_count_is_set_and_returned(monkeypatch):
    set_to = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", set_to.append)
    monkeypatch.setenv(cpu_speed.THREADS_ENV, "3")
    assert cpu_speed.apply_cpu_threads() == 3
    assert set_to == [3]


def test_the_current_thread_count_is_left_alone(monkeypatch):
    set_to = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", set_to.append)
    monkeypatch.setenv(cpu_speed.THREADS_ENV, "8")
    assert cpu_speed.apply_cpu_threads() is None
    assert set_to == []


def test_cpu_threads_boundary_floor_and_integer_division(monkeypatch):
    monkeypatch.setenv(cpu_speed.THREADS_ENV, "0")
    assert cpu_speed.cpu_threads(cores=8, load=0.0, default=8) == 1
    monkeypatch.setenv(cpu_speed.THREADS_ENV, "1")
    assert cpu_speed.cpu_threads(cores=8, load=0.0, default=8) == 1
    monkeypatch.delenv(cpu_speed.THREADS_ENV, raising=False)
    assert cpu_speed.cpu_threads(cores=10, load=15.0, default=8) is None
    got = cpu_speed.cpu_threads(cores=2, load=14.0, default=7)
    assert type(got) is int and got == 3


def test_apply_cpu_threads_reads_one_minute_load_and_missing_cpu_count(monkeypatch):
    set_to = []
    monkeypatch.delenv(cpu_speed.THREADS_ENV, raising=False)
    monkeypatch.setattr(cpu_speed.os, "cpu_count", lambda: None)
    monkeypatch.setattr(cpu_speed.os, "getloadavg", lambda: (2.5, 0.1, 0.1))
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch, "set_num_threads", set_to.append)
    assert cpu_speed.apply_cpu_threads() == 2
    assert set_to == [2]


def test_fuse_gelu_returns_exact_swap_count():
    class NewGELUActivation(torch.nn.Module):
        pass

    model = torch.nn.Sequential(NewGELUActivation(), NewGELUActivation())
    assert cpu_speed.fuse_gelu(model) == 2
    assert all(isinstance(child, torch.nn.GELU) for child in model)

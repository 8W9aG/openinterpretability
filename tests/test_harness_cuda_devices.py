"""CUDA GPU readings from nvidia-smi, and their mean over samples (harness/cuda_devices.py)."""

import subprocess
from types import SimpleNamespace

from openinterpretability.harness.runtime import cuda_devices

REAL_UTILIZATION = cuda_devices.utilization  # conftest replaces it for every test


def test_a_gpu_with_no_number_is_skipped():
    assert cuda_devices.parse_nvidia_smi("0, [N/A]\n0, 1, 2\n-1, 12\n1, 12.5\n") == {1: 12.5}


def test_nvidia_smi_is_run_and_read(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout="0, 7\n1, 60\n")

    monkeypatch.setattr(cuda_devices.subprocess, "run", run)
    assert cuda_devices._read() == {0: 7.0, 1: 60.0}
    assert calls == [
        (
            cuda_devices.NVIDIA_SMI,
            {"capture_output": True, "text": True, "timeout": 10, "check": True},
        )
    ]


def test_no_gpu_lines_or_a_failing_nvidia_smi_give_no_reading(monkeypatch):
    monkeypatch.setattr(
        cuda_devices.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="No devices")
    )
    assert cuda_devices._read() is None

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(9, args[0])

    monkeypatch.setattr(cuda_devices.subprocess, "run", fail)
    assert cuda_devices._read() is None


def test_utilization_is_each_gpus_mean_over_the_samples(monkeypatch):
    readings = iter([{0: 10.0, 1: 90.0}, {0: 30.0}])  # GPU 1 is missing from one reading
    sleeps = []
    monkeypatch.setattr(cuda_devices, "_read", lambda: next(readings))
    monkeypatch.setattr(cuda_devices.time, "sleep", sleeps.append)
    assert REAL_UTILIZATION(2, 0.5) == {0: 20.0, 1: 45.0}
    assert sleeps == [0.5]


def test_one_failed_reading_makes_the_utilization_unknown(monkeypatch):
    readings = iter([{0: 10.0}, None])
    monkeypatch.setattr(cuda_devices, "_read", lambda: next(readings))
    monkeypatch.setattr(cuda_devices.time, "sleep", lambda seconds: None)
    assert REAL_UTILIZATION(3, 0) is None


def test_choose_cuda_exact_plans_and_boundaries():
    free = cuda_devices.choose_cuda(1, {}, {0: 50.0}, 50.0)
    assert free == cuda_devices.DevicePlan("cuda", "GPU 0 is free", hint="cuda")

    busy = cuda_devices.choose_cuda(1, {0: [11, 22]}, None, 50.0)
    assert busy == cuda_devices.DevicePlan(
        "cpu",
        "GPU 0 is in use by another openinterpretability job (process 11, 22)",
        fallback=True,
        hint="cuda",
    )

    both = cuda_devices.choose_cuda(2, {0: [7]}, {1: 61.0}, 50.0)
    assert both == cuda_devices.DevicePlan(
        "cpu",
        "GPU 0 is in use by another openinterpretability job (process 7); "
        "GPU 1 is 61% busy, more than 50%",
        fallback=True,
        hint="cuda",
    )

    none = cuda_devices.choose_cuda(0, {}, None, 50.0)
    assert none == cuda_devices.DevicePlan(
        "cpu", "this machine has no CUDA GPU", fallback=False, hint="cuda"
    )


def test_plan_cuda_reads_utilization_only_when_a_gpu_is_unheld(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(cuda_devices, "holders", lambda name: [9] if name == "cuda0" else [])
    monkeypatch.setattr(cuda_devices, "utilization", lambda: calls.append(1) or {1: 45.0})
    plan = cuda_devices.plan_cuda(40.0)
    assert calls == [1] and plan.device == "cpu" and "45% busy, more than 40%" in plan.reason

    calls.clear()
    monkeypatch.setattr(cuda_devices, "holders", lambda name: [9])
    plan2 = cuda_devices.plan_cuda(40.0)
    assert calls == [] and plan2.device == "cpu" and "process 9" in plan2.reason

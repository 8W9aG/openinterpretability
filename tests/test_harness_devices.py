"""Device planner helpers: ioreg readings, lease clean-up, process checks, CPU load, MPS start."""

import subprocess
from types import SimpleNamespace

import torch

from openinterpretability.harness.runtime import devices

REAL_GPU_UTILIZATION = devices.gpu_utilization  # conftest replaces these for every test
REAL_MPS_STUCK = devices.mps_stuck

IOREG = '"PerformanceStatistics" = {"Device Utilization %"=42}'


def test_one_failed_reading_makes_the_utilization_unknown(monkeypatch):
    readings = iter([30.0, None])
    sleeps = []
    monkeypatch.setattr(devices, "_read_utilization", lambda: next(readings))
    monkeypatch.setattr(devices.time, "sleep", sleeps.append)
    assert REAL_GPU_UTILIZATION(3, 0.25) is None
    assert sleeps == [0.25]  # it waited once, between the two readings


def test_the_utilization_is_read_from_ioreg(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=IOREG)

    monkeypatch.setattr(devices.subprocess, "run", run)
    assert devices._read_utilization() == 42.0
    assert calls == [
        (
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
            {"capture_output": True, "text": True, "timeout": 5, "check": True},
        )
    ]


def test_a_missing_or_failing_ioreg_gives_no_utilization(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("ioreg")

    def slow(*args, **kwargs):
        raise subprocess.TimeoutExpired("ioreg", 5)

    for fail in (missing, slow):
        monkeypatch.setattr(devices.subprocess, "run", fail)
        assert devices._read_utilization() is None


def test_dropping_a_lease_removes_it_and_ignores_a_missing_one(tmp_path):
    lease = tmp_path / "mps" / "123"
    lease.parent.mkdir()
    lease.touch()
    devices._drop(lease)
    assert not lease.exists()
    devices._drop(lease)  # already gone: no error


def test_a_process_of_another_user_counts_as_running(monkeypatch):
    def denied(pid, signal):
        raise PermissionError(pid)

    monkeypatch.setattr(devices.os, "kill", denied)
    assert devices._running(1) is True


def test_cpu_load_is_the_load_average_over_the_cores(monkeypatch):
    monkeypatch.setattr(devices.os, "getloadavg", lambda: (3.0, 2.0, 1.0))
    monkeypatch.setattr(devices.os, "cpu_count", lambda: 4)
    assert devices.cpu_load_percent() == 75.0
    monkeypatch.setattr(devices.os, "cpu_count", lambda: None)  # unknown: one core
    assert devices.cpu_load_percent() == 300.0


def test_a_first_mps_operation_that_ends_in_time_is_no_problem(monkeypatch):
    # Run the probe's operation on the CPU, as a working GPU would run it.
    import threading

    real_ones = torch.ones
    real_thread = threading.Thread
    seen_ones = []
    seen_thread = []

    class SpyTensor:
        def __init__(self, t):
            self.t = t
            self.muls = []

        def mul(self, factor):
            self.muls.append(factor)
            return SpyTensor(self.t.mul(factor))

        def cpu(self):
            return self.t.cpu()

    def spy_ones(*args, **kwargs):
        seen_ones.append((args, kwargs))
        return SpyTensor(real_ones(*args))

    def spy_thread(*args, **kwargs):
        seen_thread.append(kwargs)
        return real_thread(*args, **kwargs)

    monkeypatch.setattr(torch, "ones", spy_ones)
    monkeypatch.setattr(torch.mps, "synchronize", lambda: None)
    monkeypatch.setattr(devices.threading, "Thread", spy_thread)
    assert devices._probe_mps(30) is None
    assert seen_ones == [((1024,), {"device": "mps"})]
    assert seen_thread[0]["daemon"] is True and seen_thread[0]["name"] == "mps-start"

    # Also verify exact failure formatting and mul(2).
    muls = []

    class SpyMul:
        def mul(self, factor):
            muls.append(factor)
            return self

        def cpu(self):
            return self

    monkeypatch.setattr(torch, "ones", lambda *a, **k: SpyMul())
    assert devices._probe_mps(30) is None and muls == [2]

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(torch, "ones", boom)
    assert devices._probe_mps(30) == "the GPU (MPS) failed at once (RuntimeError: boom)"


def test_the_mps_start_check_runs_once_in_a_process(monkeypatch):
    calls = []

    def probe(seconds):
        calls.append(seconds)
        return "the GPU (MPS) didn't start in 7 s"

    monkeypatch.setattr(devices, "mps_stuck", REAL_MPS_STUCK)
    monkeypatch.setattr(devices, "_start_checked", False)
    monkeypatch.setattr(devices, "_probe_mps", probe)
    monkeypatch.setenv(devices.START_ENV, "7")
    assert devices.mps_stuck() == "the GPU (MPS) didn't start in 7 s"
    assert devices.mps_stuck() == "the GPU (MPS) didn't start in 7 s"  # the first answer
    assert calls == [7.0]


def test_choose_read_load_notice_planned_and_ane_possible(monkeypatch):
    from openinterpretability.harness.ane import convert

    # choose defaults ane_ok=False and formats both GPU and ANE reasons.
    assert devices.choose(devices.Load({"mps": [1], "ane": []}), True, 50.0).scan is None
    both_busy = devices.choose(devices.Load({"mps": [5], "ane": [6]}), True, 50.0, ane_ok=True)
    assert both_busy.reason == (
        "another openinterpretability job uses the GPU (process 5) and "
        "another openinterpretability job uses the ANE (process 6)"
    )

    # read_load queries holders for mps and ane and skips gpu_utilization when mps is held.
    monkeypatch.setattr(devices, "holders", lambda d: {"mps": [], "ane": [9]}[d])
    monkeypatch.setattr(devices, "gpu_utilization", lambda: 42.0)
    assert devices.read_load() == devices.Load({"mps": [], "ane": [9]}, 42.0)

    monkeypatch.setattr(devices, "holders", lambda d: {"mps": [5], "ane": []}[d])
    monkeypatch.setattr(
        devices, "gpu_utilization", lambda: (_ for _ in ()).throw(AssertionError("called"))
    )
    assert devices.read_load() == devices.Load({"mps": [5], "ane": []}, None)

    # streamed_scans_skip_ane at exact threshold.
    monkeypatch.setattr(devices, "cpu_load_percent", lambda: devices.DEFAULT_CPU_BUSY_PERCENT)
    assert devices.streamed_scans_skip_ane() is None

    # notice with None, with ANE, and without ANE.
    devices.forget()
    assert devices.notice() is None
    devices._planned = devices.DevicePlan("cpu", "busy", True, scan="ane")
    assert devices.notice() == (
        "Using the CPU, because busy. Scans run on Apple's Neural Engine. "
        "Pass --device mps to share the GPU."
    )
    devices.forget()
    devices._planned = devices.DevicePlan("cpu", "busy", True, scan=None)
    assert devices.notice() == "Using the CPU, because busy. Pass --device mps to share the GPU."

    # ane_possible checks system, machine, and convert.available().
    for sys_name, mach, avail, want in (
        ("Darwin", "arm64", True, True),
        ("Linux", "arm64", True, False),
        ("Darwin", "x86_64", True, False),
        ("Darwin", "arm64", False, False),
    ):
        monkeypatch.setattr(devices.platform, "system", lambda s=sys_name: s)
        monkeypatch.setattr(devices.platform, "machine", lambda m=mach: m)
        monkeypatch.setattr(convert, "available", lambda a=avail: a)
        assert devices.ane_possible() is want

    # planned forwards busy_percent to plan_cuda and mps and ane_possible() to choose.
    from openinterpretability.harness.runtime import cuda_devices

    devices.forget()
    cuda_args = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cuda_devices, "plan_cuda", lambda p: cuda_args.append(p) or devices.DevicePlan("cuda", "ok")
    )
    devices.planned()
    assert cuda_args == [devices.DEFAULT_GPU_BUSY_PERCENT]

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    choose_args = []
    monkeypatch.setattr(devices, "read_load", lambda: devices.Load())
    monkeypatch.setattr(devices, "ane_possible", lambda: True)
    monkeypatch.setattr(
        devices, "choose", lambda *a: choose_args.append(a) or devices.DevicePlan("cpu", "ok")
    )
    for mps in (True, False):
        devices.forget()
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda m=mps: m)
        devices.planned()
    assert choose_args == [
        (devices.Load(), True, devices.DEFAULT_GPU_BUSY_PERCENT, True),
        (devices.Load(), False, devices.DEFAULT_GPU_BUSY_PERCENT, False),
    ]


def test_leases_holders_error_suppression_and_atexit(tmp_path, monkeypatch):
    from pathlib import Path

    # Default lease_root ends with "devices".
    monkeypatch.delenv(devices.LEASES_ENV, raising=False)
    root = devices.lease_root()
    assert root is not None and root.name == "devices"

    # take_lease creates parent dirs, handles existing dirs, hooks atexit, and suppresses OSError.
    nested = tmp_path / "deep" / "leases"
    monkeypatch.setenv(devices.LEASES_ENV, str(nested))
    registered = []
    monkeypatch.setattr(devices.atexit, "register", lambda fn, *a: registered.append((fn, a)))
    devices.take_lease("mps")
    lease = nested / "mps" / str(devices.os.getpid())
    assert lease.exists() and registered == [(devices._drop, (lease,))]
    lease.unlink()
    devices.take_lease("mps")  # parent already exists (exist_ok=True)
    assert lease.exists()
    lease.unlink()
    monkeypatch.setattr(Path, "mkdir", lambda *a, **k: (_ for _ in ()).throw(OSError("ro")))
    devices.take_lease("mps")  # OSError suppressed

    # holders skips non-digit files without breaking and suppresses OSError on stale unlink.
    (nested / "mps" / "a_note").touch()
    (nested / "mps" / "z_note").touch()
    (nested / "mps" / "111111").touch()
    (nested / "mps" / "999999").touch()
    monkeypatch.setattr(devices, "_running", lambda pid: pid == 111111)
    monkeypatch.setattr(Path, "unlink", lambda self: (_ for _ in ()).throw(OSError("busy")))
    assert devices.holders("mps") == [111111]


def test_gpu_failed_out_of_memory_retry_and_rerun_boundaries(monkeypatch, capsys):
    import sys
    import threading

    def bounded(fn, seconds=0.3):
        out, err = [], []

        def run():
            try:
                out.append(fn())
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(seconds)
        if t.is_alive():
            raise TimeoutError("cycle loop")
        if err:
            raise err[0]
        return out[0]

    # gpu_failed ignores CUDA when only MPS was used, and ignores non-Exception BaseExceptions.
    devices.forget()
    devices._used.add("mps")
    assert devices.gpu_failed(RuntimeError("CUDA failure")) is None
    assert devices.gpu_failed(KeyboardInterrupt("mps abort")) is None

    # __cause__ alone vs __context__ alone, plus cycle termination.
    caused = ValueError("outer")
    caused.__cause__ = RuntimeError("MPS out of memory")
    assert devices.gpu_failed(caused) == "MPS" and devices.out_of_memory(caused) is True

    ctx = ValueError("outer")
    ctx.__context__ = RuntimeError("MPS out of memory")
    assert devices.gpu_failed(ctx) == "MPS" and devices.out_of_memory(ctx) is True

    a, b = RuntimeError("a"), RuntimeError("b")
    a.__cause__, b.__cause__ = b, a
    assert bounded(lambda: devices.gpu_failed(a)) is None
    assert bounded(lambda: devices.out_of_memory(a)) is False

    # retry forwards (sys.executable, sys.orig_argv) on CUDA OOM and (exc, gpu) to rerun_on_cpu.
    exec_calls = []
    monkeypatch.setattr(devices.os, "execve", lambda *a: exec_calls.append(a))
    monkeypatch.delenv(devices.BATCH_SCALE_ENV, raising=False)
    devices.retry(RuntimeError("CUDA out of memory"), "CUDA")
    assert exec_calls[0][:2] == (sys.executable, sys.orig_argv)

    reruns = []
    monkeypatch.setattr(devices, "rerun_on_cpu", lambda *a: reruns.append(a))
    err = RuntimeError("boom")
    devices.retry(err, "MPS")
    assert reruns == [(err, "MPS")]

    # rerun_on_cpu default gpu="MPS", 200-char truncation, blank-message fallback, and exact notice.
    monkeypatch.undo()
    monkeypatch.setattr(devices.os, "execve", lambda *a: exec_calls.append(a))
    capsys.readouterr()
    devices.rerun_on_cpu(RuntimeError("x" * 250))
    assert capsys.readouterr().err == (
        f"The GPU (MPS) failed ({'x' * 200}). Running the command again on the CPU. For a "
        "model above about 1B parameters that can take hours. Progress lines follow.\n"
    )

    devices.rerun_on_cpu(RuntimeError("   "))
    assert "The GPU (MPS) failed (RuntimeError)." in capsys.readouterr().err

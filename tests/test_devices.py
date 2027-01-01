"""Device choice: ``--device auto`` picks CUDA, then Apple's GPU if it is free, then the CPU."""

import os
import subprocess
import sys

import pytest
import torch

from openinterpretability.cli import resolve_device
from openinterpretability.harness.runtime import devices
from tests.conftest import CHILD_SECONDS, FakeTokenizer, child_env, on_apple_accelerator

REAL_GPU_UTILIZATION = devices.gpu_utilization  # conftest replaces it for every test
REAL_MPS_STUCK = devices.mps_stuck


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"), [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]
)
def test_auto_prefers_cuda_then_mps(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"


def test_the_planner_uses_a_free_gpu():
    plan = devices.choose(devices.Load({"mps": []}, 3.0), True, 50.0)
    assert (plan.device, plan.fallback) == ("mps", False)


def test_another_openinterpretability_job_on_the_gpu_sends_this_one_to_the_cpu():
    plan = devices.choose(devices.Load({"mps": [41, 42]}, None), True, 50.0)
    assert (plan.device, plan.fallback) == ("cpu", True)
    assert plan.reason == "another openinterpretability jobs use the GPU (process 41, 42)"


def test_a_busy_gpu_sends_the_job_to_the_cpu():
    assert devices.choose(devices.Load({"mps": []}, 51.0), True, 50.0).device == "cpu"
    assert devices.choose(devices.Load({"mps": []}, 50.0), True, 50.0).device == "mps"


def test_no_apple_gpu_means_the_cpu_without_a_fallback_note():
    plan = devices.choose(devices.Load(), False, 50.0)
    assert (plan.device, plan.fallback) == ("cpu", False)
    assert plan.reason == "this machine has no Apple GPU"


def test_an_unreadable_utilization_does_not_count_as_busy():
    assert devices.choose(devices.Load({"mps": []}, None), True, 50.0).device == "mps"


def test_utilization_is_read_from_ioreg_output():
    out = '"PerformanceStatistics" = {"Tiler Utilization %"=53,"Device Utilization %"=84}'
    assert devices.parse_utilization(out) == 84.0
    assert devices.parse_utilization("nothing here") is None


def test_the_utilization_is_a_mean_of_samples(monkeypatch):
    readings = iter([0.0, 100.0, 50.0])
    monkeypatch.setattr(devices, "_read_utilization", lambda: next(readings))
    assert REAL_GPU_UTILIZATION(3, 0) == 50.0


def test_leases_of_running_processes_count_and_stopped_ones_go():
    folder = devices.lease_root() / "mps"
    folder.mkdir(parents=True)
    parent = os.getppid()  # running
    stopped = subprocess.Popen([sys.executable, "-c", "pass"])
    stopped.wait()
    for pid in (parent, stopped.pid, os.getpid()):
        (folder / str(pid)).touch()
    assert devices.holders("mps") == [parent]  # not this process, not the stopped one
    assert not (folder / str(stopped.pid)).exists()


def test_a_process_on_mps_takes_a_lease_that_others_see():
    devices.take_lease("mps")
    assert (devices.lease_root() / "mps" / str(os.getpid())).exists()
    assert devices.holders("mps") == []  # a process does not count its own lease


def test_auto_falls_back_once_with_a_note(monkeypatch, capsys):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(devices, "holders", lambda device: [7])
    assert resolve_device("auto") == "cpu"
    assert resolve_device("auto") == "cpu"
    assert (
        capsys.readouterr().err.count("Using the CPU, because another openinterpretability job")
        == 1
    )


def test_leases_can_be_turned_off(monkeypatch):
    monkeypatch.setenv(devices.LEASES_ENV, "off")
    devices.take_lease("mps")
    assert devices.holders("mps") == []


def _oom():
    try:
        raise RuntimeError("MPS backend out of memory (MPS allocated: 40 GB)")
    except RuntimeError as inner:
        raise ValueError("the scan failed") from inner


def test_an_mps_error_in_a_process_on_mps_is_retried():
    devices.take_lease("mps")
    with pytest.raises(ValueError) as caught:
        _oom()
    assert devices.gpu_failed(caught.value)  # found down the chain
    assert not devices.gpu_failed(RuntimeError("index out of range"))


def test_no_retry_without_mps_or_twice(monkeypatch):
    with pytest.raises(ValueError) as caught:
        _oom()
    assert not devices.gpu_failed(caught.value)  # this process never ran on MPS
    devices.take_lease("mps")
    monkeypatch.setenv(devices.FORCE_ENV, "cpu")
    assert not devices.gpu_failed(caught.value)  # a retry already


def test_a_retry_forces_every_model_onto_the_cpu(monkeypatch):
    monkeypatch.setenv(devices.FORCE_ENV, "cpu")
    assert resolve_device("auto") == "cpu" and resolve_device("mps") == "cpu"


def test_main_runs_the_command_again_on_the_cpu(monkeypatch, capsys):
    import openinterpretability.cli as cli_module

    def failing(**_):
        devices.take_lease("mps")
        _oom()

    calls = []
    monkeypatch.setattr(cli_module, "cli", failing)
    monkeypatch.setattr(
        os, "execve", lambda *a: calls.append(a) or (_ for _ in ()).throw(SystemExit(0))
    )
    with pytest.raises(SystemExit):
        cli_module.main()
    (exe, argv, env) = calls[0]
    assert exe == sys.executable and argv == sys.orig_argv and env[devices.FORCE_ENV] == "cpu"
    assert "Running the command again on the CPU" in capsys.readouterr().err


def _run_main(monkeypatch, failing):
    import openinterpretability.cli as cli_module

    calls = []
    monkeypatch.setattr(cli_module, "cli", failing)
    monkeypatch.setattr(
        os, "execve", lambda *a: calls.append(a) or (_ for _ in ()).throw(SystemExit(0))
    )
    with pytest.raises(SystemExit):
        cli_module.main()
    return calls[0][2]  # the new process's environment


def test_a_cuda_oom_retries_on_the_gpu_with_smaller_batches_then_the_cpu(monkeypatch, capsys):
    monkeypatch.delenv(devices.BATCH_SCALE_ENV, raising=False)

    def cuda_oom(**_):
        devices.take_lease("cuda:0")
        raise RuntimeError("CUDA out of memory. Tried to allocate 280.00 MiB")

    env = _run_main(monkeypatch, cuda_oom)
    assert env[devices.BATCH_SCALE_ENV] == str(devices.SMALLER_BATCHES)
    assert devices.FORCE_ENV not in env  # still the GPU
    assert "on the GPU, with batches 4 times smaller" in capsys.readouterr().err
    monkeypatch.setenv(devices.BATCH_SCALE_ENV, str(devices.SMALLER_BATCHES))
    assert devices.batch_scale() == devices.SMALLER_BATCHES
    devices.forget()
    env = _run_main(monkeypatch, cuda_oom)  # the second failure goes to the CPU
    assert env[devices.FORCE_ENV] == "cpu" and devices.BATCH_SCALE_ENV not in env
    assert "can take hours" in capsys.readouterr().err


def test_batch_scale_reads_the_retry_setting(monkeypatch):
    monkeypatch.delenv(devices.BATCH_SCALE_ENV, raising=False)
    assert devices.batch_scale() == 1
    monkeypatch.setenv(devices.BATCH_SCALE_ENV, "nonsense")
    assert devices.batch_scale() == 1
    assert devices.out_of_memory(RuntimeError("x")) is False
    assert devices.out_of_memory(MemoryError())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's GPU")
@on_apple_accelerator
def test_an_mps_scan_reproduces_on_the_cpu(tmp_path):
    # Run in a fresh subprocess so Metal is not initialized in the parent process (fork-safe).
    code = (
        "import copy, torch; "
        "from transformers import GPT2Config, GPT2LMHeadModel; "
        "from openinterpretability.harness.hooks import NeuronHookRunner; "
        "from openinterpretability.harness.scanning.scan import scan_neuron; "
        "from openinterpretability.reproduce import DEFAULT_TOLERANCE; "
        "from tests.conftest import CHILD_SECONDS, FakeTokenizer, child_env, on_apple_accelerator; "
        "from tests.test_agents import TEXTS; "
        "torch.manual_seed(0); "
        "model = GPT2LMHeadModel(GPT2Config("
        "vocab_size=16, n_positions=64, n_embd=32, n_layer=2, n_head=2)); "
        "model.eval(); "
        "cpu = NeuronHookRunner(model, FakeTokenizer()); "
        "mps = NeuronHookRunner(copy.deepcopy(model).to('mps'), FakeTokenizer()); "
        "texts = [t * 3 for t in TEXTS]; "
        "on_cpu = scan_neuron(cpu, texts, 1, 2, 'positive', batch_tokens=64); "
        "on_mps = scan_neuron(mps, texts, 1, 2, 'positive', batch_tokens=64); "
        "scale = max(on_cpu.values); "
        "pairs = zip(on_mps.values, on_cpu.values, strict=True); "
        "assert all(DEFAULT_TOLERANCE.close(m, c, scale) for m, c in pairs); "
        "assert [ex.text for ex in on_mps.examples] == [ex.text for ex in on_cpu.examples]"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        timeout=CHILD_SECONDS,
        env=child_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr


# -- a first MPS operation that never ends -----------------------------------


def test_a_first_mps_operation_that_never_ends_sends_the_job_to_the_cpu(monkeypatch, capsys):
    import time

    monkeypatch.setattr(devices, "mps_stuck", REAL_MPS_STUCK)
    monkeypatch.setattr(torch, "ones", lambda *a, **k: time.sleep(5))  # as the Metal hang
    monkeypatch.setenv(devices.START_ENV, "0.2")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("mps") == "cpu"
    assert "didn't start in 0.2 s" in capsys.readouterr().err
    assert not (devices.lease_root() / "mps" / str(os.getpid())).exists()  # no lease


def test_a_first_mps_operation_that_fails_is_reported_at_once(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no Metal device")

    monkeypatch.setattr(torch, "ones", broken)
    assert "failed at once" in devices._probe_mps(30)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's GPU")
@on_apple_accelerator
def test_a_working_gpu_starts_in_time(tmp_path):
    # Run in a fresh subprocess so Metal is not initialised in a parent that mutmut forks.
    code = (
        "from openinterpretability.harness.runtime import devices; "
        "assert devices._probe_mps(60) is None"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=CHILD_SECONDS,
        env=child_env(tmp_path),
    )
    assert done.returncode == 0, done.stderr


# -- what the record says about the device ------------------------------------


def _environment(tiny_gpt2):
    from openinterpretability.harness.hooks import NeuronHookRunner
    from openinterpretability.harness.runtime.environment import run_environment

    return run_environment(NeuronHookRunner(tiny_gpt2, FakeTokenizer()))


def test_the_record_names_the_hardware_and_the_os(tiny_gpt2):
    env = _environment(tiny_gpt2)
    assert env.device == "cpu" and env.device_name and env.os
    assert "pid" not in env.os.lower()  # nothing personal: no hostname or user name


@pytest.mark.parametrize(
    ("asked", "holders", "choice"),
    [
        ("auto", [], "auto: mps, because the GPU is free"),
        (
            "auto",
            [41],
            "auto: cpu, because another openinterpretability job uses the GPU (process 41)",
        ),
        ("cpu", [], "--device cpu"),
        ("ane", [], "ane: scans on the ane, the rest on mps, because the GPU is free"),
    ],
)
def test_the_record_says_how_the_device_was_chosen(monkeypatch, tiny_gpt2, asked, holders, choice):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(devices, "holders", lambda device: holders if device == "mps" else [])
    resolve_device(asked)
    assert _environment(tiny_gpt2).device_choice == choice


def test_a_retry_and_a_stuck_gpu_are_recorded(monkeypatch, tiny_gpt2):
    monkeypatch.setenv(devices.FORCE_ENV, "cpu")
    resolve_device("auto")
    assert _environment(tiny_gpt2).device_choice == "cpu: a retry after the GPU failed"
    monkeypatch.delenv(devices.FORCE_ENV)
    devices.forget()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(devices, "mps_stuck", lambda: "the GPU (MPS) didn't start in 120 s")
    resolve_device("mps")
    assert (
        _environment(tiny_gpt2).device_choice
        == "mps: cpu, because the GPU (MPS) didn't start in 120 s"
    )


@pytest.mark.parametrize(("load", "skips"), [(10.0, True), (80.0, False)])
def test_a_streamed_scan_leaves_the_ane_only_while_the_cpu_is_free(monkeypatch, load, skips):
    monkeypatch.setattr(devices, "cpu_load_percent", lambda: load)
    why = devices.streamed_scans_skip_ane()
    assert (why is not None) == skips
    assert why is None or "the CPU is free (load 10% of its cores)" in why


def test_device_ane_keeps_a_streamed_scan_on_the_ane(monkeypatch):
    monkeypatch.setattr(devices, "cpu_load_percent", lambda: 0.0)
    devices.force_ane()
    assert devices.streamed_scans_skip_ane() is None


# -- CUDA --------------------------------------------------------------------


def test_nvidia_smi_output_gives_each_gpus_utilization():
    from openinterpretability.harness.runtime.cuda_devices import parse_nvidia_smi

    assert parse_nvidia_smi("0, 3\n1, 97\n") == {0: 3.0, 1: 97.0}
    assert parse_nvidia_smi("No devices were found") == {}


def test_the_first_free_cuda_gpu_is_chosen():
    from openinterpretability.harness.runtime.cuda_devices import choose_cuda

    plan = choose_cuda(3, {0: [11]}, {1: 95.0, 2: 4.0}, 50.0)
    assert (plan.device, plan.fallback) == ("cuda:2", False)
    assert choose_cuda(1, {}, {0: 2.0}, 50.0).device == "cuda"  # one GPU keeps "cuda"


def test_every_busy_cuda_gpu_sends_the_job_to_the_cpu_with_a_cuda_hint():
    from openinterpretability.harness.runtime.cuda_devices import choose_cuda

    plan = choose_cuda(2, {0: [11]}, {1: 99.0}, 50.0)
    assert (plan.device, plan.fallback, plan.hint) == ("cpu", True, "cuda")
    assert "GPU 0 is in use" in plan.reason and "GPU 1 is 99% busy" in plan.reason


def test_auto_on_cuda_skips_a_gpu_another_job_holds(monkeypatch, capsys):
    from openinterpretability.harness.runtime import cuda_devices

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(cuda_devices, "holders", lambda name: [7] if name == "cuda0" else [])
    assert resolve_device("auto") == "cuda:1"
    assert (devices.lease_root() / "cuda1" / str(os.getpid())).exists()


def test_cuda_leases_are_named_by_gpu():
    assert devices.lease_name("cuda") == "cuda0" and devices.lease_name("cuda:3") == "cuda3"
    assert devices.lease_name("mps") == "mps" and devices.lease_name("cpu") is None


def test_a_cuda_out_of_memory_error_is_retried_on_the_cpu():
    devices.take_lease("cuda:1")
    assert devices.gpu_failed(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB")) == "CUDA"
    assert devices.gpu_failed(RuntimeError("MPS backend out of memory")) is None  # not used


def test_a_long_run_takes_the_gpu_once_it_is_free(monkeypatch, capsys):
    # #7857: a sister run that began while another job held the GPU stayed on the CPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(devices, "ane_possible", lambda: False)
    busy, free = devices.Load({"mps": [41]}, None), devices.Load({"mps": []}, None)
    loads = iter([busy, busy, free])
    monkeypatch.setattr(devices, "read_load", lambda: next(loads))
    assert resolve_device("auto") == "cpu"
    assert "another openinterpretability job uses the GPU" in capsys.readouterr().err
    assert resolve_device("auto") == "cpu"  # the plan holds until a replan
    devices.replan()
    assert resolve_device("auto") == "cpu"  # still busy: the notice says so again
    assert "another openinterpretability job uses the GPU" in capsys.readouterr().err
    devices.replan()
    assert resolve_device("auto") == "mps"
    devices.replan()  # a plan that took the GPU stays
    assert devices.planned().device == "mps"


def test_a_forced_ane_plan_is_kept(monkeypatch):
    plan = devices.DevicePlan("cpu", "busy", fallback=True)
    monkeypatch.setattr(devices, "_planned", plan)
    monkeypatch.setattr(devices, "_forced_ane", True)
    devices.replan()
    assert devices._planned is plan
    monkeypatch.setattr(devices, "_forced_ane", False)
    devices.replan()
    assert devices._planned is None


def test_the_sister_runs_plan_again_before_each_auto_load(monkeypatch):
    from openinterpretability import cli_sisters

    calls = []
    monkeypatch.setattr(devices, "replan", lambda: calls.append("replan"))
    monkeypatch.setattr(cli_sisters, "_load_runner", lambda *a: calls.append(a) or "runner")
    assert cli_sisters._load("m", "rev", "auto") == "runner"
    assert cli_sisters._load("m", None, "mps") == "runner"
    assert calls == ["replan", ("m", "auto", "float32", "rev"), ("m", "mps", "float32", None)]

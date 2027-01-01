"""Device planner: with ``--device auto``, use a GPU only when it is free.

This module plans for Apple's GPU (MPS). ``cuda_devices.py`` plans for CUDA GPUs with
the same leases and threshold, and chooses the first free GPU.

Two things make the GPU busy. One is another ``open-interpretability`` process that uses it. Each
process that runs a model on MPS keeps a *lease*. That is an empty file named for its
process id, in ``$OPENINTERPRETABILITY_DEVICE_LEASES`` (default
``~/.cache/openinterpretability/devices/mps/``). The planner ignores and removes the lease of a
process that stopped. The other is load from other programs. The planner reads the GPU's ``Device
Utilization %`` from ``ioreg``. It takes the mean of :data:`GPU_SAMPLES` readings, because one
reading changes much from second to second. Above ``$OPENINTERPRETABILITY_GPU_BUSY_PERCENT``
(default :data:`DEFAULT_GPU_BUSY_PERCENT`), the GPU is busy.

When the GPU is busy, the order is MPS, then the ANE, then the CPU. The ANE is Apple's
Neural Engine. If this Mac can run Core ML and no other job has a lease on the ANE, the
scans' forward passes run there (``harness/ane/``). The rest runs on the CPU. Else everything runs
on the CPU. The CPU is slower than a free GPU. But two processes on one GPU can slow down
each other, and one such run gave wrong results (docs/experiments.md, Devices).
``--device mps`` uses the GPU even when it is busy. ``--device ane`` runs the scans on
the ANE, and the rest where the planner puts it.

A model that streams (``--memory stream``) is the exception. Its scan on the CPU reads
each layer once for the whole corpus, and with the CPU free that is faster than the ANE.
On a 50,000-token Qwen2.5-0.5B scan, the CPU's pass took about 16 s. The ANE's took
39 s, and it needed 40 s more to measure the top pieces again. So a streamed model's
scans use the ANE only if the CPU is busy too. That is a load average of at least
``$OPENINTERPRETABILITY_CPU_BUSY_PERCENT`` (default :data:`DEFAULT_CPU_BUSY_PERCENT`) of its cores.

A process plans once, and every model it loads after that uses the same device.
"""

from __future__ import annotations

import atexit
import os
import platform
import subprocess
import threading  # noqa: F401 - re-exported for tests that patch devices.threading
import time
from contextlib import suppress
from pathlib import Path

from openinterpretability.core.runtime.cache_dirs import cache_root
from openinterpretability.harness.runtime.device_helpers import (  # noqa: F401 - re-exported
    BATCH_SCALE_ENV,
    DEFAULT_START_SECONDS,
    FORCE_ENV,
    SMALLER_BATCHES,
    START_ENV,
    _drop,
    _exec_rerun_on_cpu,
    _exec_smaller_batches,
    _probe_mps,
    _running,
)
from openinterpretability.harness.runtime.device_plan import (  # noqa: F401  (re-exported)
    _UTILIZATION,
    DevicePlan,
    Load,
    _busy,
    choose,
    lease_name,
    parse_utilization,
)
from openinterpretability.harness.runtime.device_retry import (  # noqa: F401  (re-exported)
    batch_scale,
    forced,
    out_of_memory,
)

LEASES_ENV = "OPENINTERPRETABILITY_DEVICE_LEASES"  # lease directory, or "off"
GPU_BUSY_ENV = "OPENINTERPRETABILITY_GPU_BUSY_PERCENT"
# Idle reads 1%, one job 93-97% (docs/analyses/device-contention.md).
DEFAULT_GPU_BUSY_PERCENT = 50.0
CPU_BUSY_ENV = "OPENINTERPRETABILITY_CPU_BUSY_PERCENT"
DEFAULT_CPU_BUSY_PERCENT = 50.0  # the 1-minute load average, as a share of the cores
GPU_SAMPLES = 5
GPU_SAMPLE_SECONDS = 0.4


def busy_percent() -> float:
    """``$OPENINTERPRETABILITY_GPU_BUSY_PERCENT``, else :data:`DEFAULT_GPU_BUSY_PERCENT`.

    Returns:
        The percentage.

    Examples:
        >>> getfixture("monkeypatch").setenv(GPU_BUSY_ENV, "80")
        >>> busy_percent()
        80.0
    """
    return float(os.environ.get(GPU_BUSY_ENV) or DEFAULT_GPU_BUSY_PERCENT)


def read_load() -> Load:
    """The other processes on MPS and the ANE, and the GPU's utilization if no job is on it.

    Returns:
        The load.
    """
    jobs = {"mps": holders("mps"), "ane": holders("ane")}
    return Load(jobs, None if jobs["mps"] else gpu_utilization())


def gpu_utilization(samples: int = GPU_SAMPLES, seconds: float = GPU_SAMPLE_SECONDS):
    """Return the mean of ``samples`` GPU utilization readings, or ``None`` if ``ioreg`` fails.

    Args:
        samples: Number of utilization readings to average.
        seconds: Delay in seconds between consecutive readings.

    Returns:
        The mean percentage, or ``None``.
    """
    readings = []
    for i in range(samples):
        if i:
            time.sleep(seconds)
        value = _read_utilization()
        if value is None:
            return None
        readings.append(value)
    return sum(readings) / len(readings)


def _read_utilization() -> float | None:
    """Query ``ioreg`` once and parse the Apple GPU utilization percentage."""
    try:
        out = subprocess.run(
            ["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_utilization(out)


def lease_root() -> Path | None:
    """``$OPENINTERPRETABILITY_DEVICE_LEASES``, else ``<cache folder>/devices``; None if off.

    Returns:
        The folder, or ``None``.

    Examples:
        >>> getfixture("monkeypatch").setenv(LEASES_ENV, "off")
        >>> lease_root() is None
        True
    """
    return cache_root(LEASES_ENV, "devices")


def holders(device: str) -> list[int]:
    """Return process ids of other running processes with a lease on ``device``.

    It removes the leases of processes that have stopped.

    Args:
        device: Lease folder name for the device (such as ``mps``, ``ane``, or ``cuda0``).

    Returns:
        The process ids, sorted.

    Examples:
        >>> getfixture("monkeypatch").setenv(LEASES_ENV, str(getfixture("tmp_path")))
        >>> holders("mps")
        []
    """
    root = lease_root()
    folder = root / device if root else None
    if folder is None or not folder.is_dir():
        return []
    found = []
    for lease in folder.iterdir():
        if not lease.name.isdigit() or int(lease.name) == os.getpid():
            continue
        if _running(int(lease.name)):
            found.append(int(lease.name))
        else:
            with suppress(OSError):
                lease.unlink()
    return sorted(found)


_used: set[str] = set()  # devices that this process ran models on


def take_lease(device: str) -> None:
    """Record that this process uses the GPU ``device``, until it stops.

    Args:
        device: PyTorch device string to lease when it refers to a GPU.

    Examples:
        >>> take_lease("cpu")  # only a GPU has a lease
    """
    name = lease_name(device)
    if name is None:
        return
    _used.add(name)
    root = lease_root()
    if root is None:
        return
    lease = root / name / str(os.getpid())
    if lease.exists():
        return
    with suppress(OSError):
        lease.parent.mkdir(parents=True, exist_ok=True)
        lease.touch()
        atexit.register(_drop, lease)


_choice: str | None = None  # how this process chose its device, for the record


def note_choice(text: str) -> None:
    """Record how this process chose its device (``RunEnvironment.device_choice``).

    Args:
        text: Human-readable summary of the device selection decision.

    Examples:
        >>> note_choice("--device cpu")
        >>> choice()
        '--device cpu'
        >>> forget()
    """
    global _choice
    _choice = text


def choice() -> str | None:
    """How this process chose its device, or None if nothing chose it (e.g., in a test).

    Returns:
        The text, or ``None``.

    Examples:
        >>> forget()
        >>> choice() is None
        True
    """
    return _choice


_planned: DevicePlan | None = None
_noticed = False
_forced_ane = False


def force_ane() -> None:
    """Run scans on the ANE whatever the plan says (``--device ane``).

    Examples:
        >>> force_ane()
        >>> scans_on_ane()
        True
        >>> forget()
    """
    global _forced_ane
    _forced_ane = True


def cpu_load_percent() -> float:
    """The 1-minute load average, as a percentage of the CPU's cores.

    Returns:
        The percentage. It can be more than 100.

    Examples:
        >>> cpu_load_percent() >= 0
        True
    """
    return 100.0 * os.getloadavg()[0] / (os.cpu_count() or 1)


def streamed_scans_skip_ane() -> str | None:
    """Why a streamed model's scans run on the CPU and not on the planned ANE, or None.

    The CPU's scan of a streamed model is faster than the ANE's when the CPU is free.
    ``--device ane`` keeps the ANE.

    Returns:
        The reason, or ``None``.

    Examples:
        >>> force_ane()
        >>> streamed_scans_skip_ane() is None
        True
        >>> forget()
    """
    if _forced_ane:
        return None
    load = cpu_load_percent()
    if load >= float(os.environ.get(CPU_BUSY_ENV) or DEFAULT_CPU_BUSY_PERCENT):
        return None
    return f"the model streams and the CPU is free (load {load:.0f}% of its cores)"


def scans_on_ane() -> bool:
    """True if scans should run on the ANE: ``--device ane``, or the plan's choice.

    Returns:
        Whether they should.

    Examples:
        >>> forget()
        >>> scans_on_ane()  # nothing planned yet
        False
    """
    return _forced_ane or (_planned is not None and _planned.scan == "ane")


def notice() -> str | None:
    """At the first call only: why the plan did not use a busy GPU. Else None.

    Returns:
        The notice, or ``None``.

    Examples:
        >>> forget()
        >>> notice() is None  # nothing planned yet
        True
    """
    global _noticed
    if _noticed or _planned is None or not _planned.fallback:
        return None
    _noticed = True
    ane = " Scans run on Apple's Neural Engine." if _planned.scan == "ane" else ""
    return (
        f"Using the CPU, because {_planned.reason}.{ane} "
        f"Pass --device {_planned.hint} to share the GPU."
    )


def planned() -> DevicePlan:
    """This process's plan, made at the first call.

    Returns:
        The plan.
    """
    global _planned
    if _planned is None:
        import torch

        if torch.cuda.is_available():
            from openinterpretability.harness.runtime.cuda_devices import plan_cuda

            _planned = plan_cuda(busy_percent())
        else:
            mps = torch.backends.mps.is_available()
            _planned = choose(read_load(), mps, busy_percent(), mps and ane_possible())
    return _planned


def replan() -> None:
    """Plan again at the next :func:`planned` if this process fell back from a busy GPU (#7857).

    A long run loads its models many times. One that started while another job held the GPU
    took the CPU, and kept it after the GPU was free. Called before each load, this lets the
    load take the GPU once it is free. A plan that chose the GPU, a forced device and a
    forced ANE are kept.

    >>> replan()  # nothing planned yet: nothing to forget
    """
    global _planned, _noticed
    if _planned is not None and _planned.fallback and not _forced_ane:
        _planned, _noticed = None, False


def ane_possible() -> bool:
    """True if this machine can run Core ML models on the ANE: a Mac with coremltools.

    Returns:
        Whether it can.
    """
    from openinterpretability.harness.ane import convert

    return platform.system() == "Darwin" and platform.machine() == "arm64" and convert.available()


def forget() -> None:
    """Make the next :func:`planned` plan again (for tests).

    Examples:
        >>> force_ane()
        >>> forget()
        >>> scans_on_ane()
        False
    """
    global _planned, _noticed, _forced_ane, _start_checked, _choice
    _planned, _noticed, _forced_ane, _start_checked, _choice = None, False, False, False, None
    _used.clear()


def gpu_failed(exc: BaseException) -> str | None:
    """Return ``MPS`` or ``CUDA`` if ``exc`` is a retryable GPU failure, else ``None``.

    It matches when this process ran a model on that GPU and an exception in the chain
    names it. A command that is a retry already is not retried.

    Args:
        exc: Top-level exception raised by the command.

    Returns:
        The GPU's label, or ``None``.

    Examples:
        >>> forget()
        >>> gpu_failed(RuntimeError("MPS backend failed")) is None  # no model ran on a GPU here
        True
    """
    if forced():
        return None
    kinds = {"mps"} & _used | ({"cuda"} if any(u.startswith("cuda") for u in _used) else set())
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, Exception):
            text = str(exc).lower()
            if found := next((k for k in sorted(kinds) if k in text), None):
                return found.upper()
        exc = exc.__cause__ or exc.__context__
    return None


def retry(exc: BaseException, gpu: str) -> None:
    """Run this command again after a GPU failure: smaller GPU batches first, else CPU.

    A CUDA out-of-memory error first gets one more run on the GPU, with batches
    :data:`SMALLER_BATCHES` times smaller. A large model is far faster there than on the
    CPU. Any other failure, or a second one, goes to the CPU (:func:`rerun_on_cpu`).

    Args:
        exc: Failure raised by the GPU run.
        gpu: GPU label (``CUDA`` or ``MPS``) that failed.
    """
    if gpu == "CUDA" and out_of_memory(exc) and batch_scale() == 1:
        _exec_smaller_batches(gpu)
    rerun_on_cpu(exc, gpu)


def rerun_on_cpu(exc: BaseException, gpu: str = "MPS") -> None:
    """Run this command again from the start, in a new process, with every model on the CPU.

    The new process has none of the GPU's state. Files that the first run wrote are
    written again.

    Args:
        exc: Failure that triggered the CPU fallback.
        gpu: GPU label (``MPS`` or ``CUDA``) shown in the notice.
    """
    _exec_rerun_on_cpu(exc, gpu)


_start_checked: str | None | bool = False  # False: not checked yet


def mps_stuck() -> str | None:
    """Why this process can't use MPS, or None if a first operation on it ends in time.

    Several processes that start on MPS at the same moment can each stop for good in
    Metal's compiler. It opens Metal's shared cache of compiled programs on disk
    (docs/analyses/device-contention.md). So a first small operation runs on a
    background thread. The process waits for it at most ``$OPENINTERPRETABILITY_MPS_START_SECONDS``
    (default :data:`DEFAULT_START_SECONDS`). The check runs once in a process.

    Returns:
        The reason, or ``None``.
    """
    global _start_checked
    if _start_checked is False:
        _start_checked = _probe_mps(float(os.environ.get(START_ENV) or DEFAULT_START_SECONDS))
    return _start_checked

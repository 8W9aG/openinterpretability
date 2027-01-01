"""Choose a device from what the planner saw, with no reading of this machine.

:mod:`openinterpretability.harness.runtime.devices` reads the machine and exports every name here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_UTILIZATION = re.compile(r'"Device Utilization %"=(\d+)')


@dataclass(frozen=True)
class Load:
    """What the planner saw: other processes on each device, and the GPU's utilization."""

    jobs: dict[str, list[int]] = field(default_factory=dict)  # device -> process ids
    gpu_percent: float | None = None  # mean utilization, or None if it was not read


@dataclass(frozen=True)
class DevicePlan:
    """The device to use, and why."""

    device: str
    reason: str
    fallback: bool = False  # True when a busy device was not used
    scan: str | None = None  # "ane" when scans run on Apple's Neural Engine
    hint: str = "mps"  # the --device value that uses the GPU even when it is busy


def choose(
    load: Load, mps_available: bool, busy_percent: float, ane_ok: bool = False
) -> DevicePlan:
    """Return the device plan for ``load``: MPS if free, else ANE for scans, else CPU.

    With the ANE, the scans' forward passes run there, and the rest runs on the CPU.

    Args:
        load: Active device leases and GPU utilization snapshot.
        mps_available: Whether this machine has an Apple GPU available to PyTorch.
        busy_percent: GPU utilization percentage threshold above which the GPU counts as busy.
        ane_ok: Whether this machine can run Core ML models on the ANE.

    Returns:
        The plan, with its reason.

    Examples:
        >>> choose(Load(gpu_percent=1.0), mps_available=True, busy_percent=50.0).device
        'mps'
        >>> choose(Load(gpu_percent=95.0), mps_available=True, busy_percent=50.0).reason
        'the GPU is 95% busy, more than 50%'
    """
    if not mps_available:
        return DevicePlan("cpu", "this machine has no Apple GPU")
    busy = _busy(load.jobs.get("mps"), "the GPU", load.gpu_percent, busy_percent)
    if busy is None:
        return DevicePlan("mps", "the GPU is free")
    if ane_ok and not load.jobs.get("ane"):
        return DevicePlan("cpu", busy, True, scan="ane")
    if ane_ok:
        busy += " and " + _busy(load.jobs["ane"], "the ANE")
    return DevicePlan("cpu", busy, True)


def _busy(
    others: list[int] | None, name: str, percent: float | None = None, limit: float | None = None
) -> str | None:
    """Return why ``name`` is busy, or ``None`` when it is free.

    Args:
        others: Process ids of other jobs holding a lease on ``name``.
        name: Human-readable device label used in the reason text.
        percent: Measured device utilization percentage, or ``None`` when unknown.
        limit: Utilization percentage above which the device counts as busy.
    """
    if others:
        ids = ", ".join(str(pid) for pid in others)
        noun = "job uses" if len(others) == 1 else "jobs use"
        return f"another openinterpretability {noun} {name} (process {ids})"
    if percent is not None and limit is not None and percent > limit:
        return f"{name} is {percent:.0f}% busy, more than {limit:.0f}%"
    return None


def parse_utilization(ioreg_output: str) -> float | None:
    """Return the largest ``Device Utilization %`` in ``ioreg`` output, or ``None``.

    Args:
        ioreg_output: Raw stdout text from ``ioreg -r -d 1 -c IOAccelerator``.

    Returns:
        The percentage, or ``None``.

    Examples:
        >>> parse_utilization('"Device Utilization %"=97')
        97.0
    """
    values = [float(v) for v in _UTILIZATION.findall(ioreg_output)]
    return max(values) if values else None


def lease_name(device: str) -> str | None:
    """Return the lease folder name of a GPU device, or ``None`` for non-GPU devices.

    Args:
        device: PyTorch device string such as ``mps``, ``cuda``, ``cuda:1``, or ``cpu``.

    Returns:
        The folder's name, or ``None``.

    Examples:
        >>> lease_name("cuda:1"), lease_name("mps"), lease_name("cpu")
        ('cuda1', 'mps', None)
    """
    if device == "mps":
        return "mps"
    if device.startswith("cuda"):
        return f"cuda{device.partition(':')[2] or 0}"
    return None

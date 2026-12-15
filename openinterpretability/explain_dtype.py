"""Precision helpers for ``explain`` attribution graphs (#9162).

CPU float32 kernels add 1–2% noise to attention-head attributions. Unstreamed float32 CPU
runners run :class:`openinterpretability.explain.Graph` in float64, then restore float32.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


def _model_dtype(runner) -> torch.dtype:
    """Return the dtype of ``runner``'s first weight parameter.

    Args:
        runner: Hook runner holding the loaded model.

    Returns:
        The floating-point dtype of the model's parameters.
    """
    return next(runner.model.parameters()).dtype


def site_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Return the accumulation dtype for ``tensor``: at least float32, keeping float64.

    Args:
        tensor: Captured activation or gradient tensor from ``Graph``.

    Returns:
        ``torch.float64`` for float64 tensors, else ``torch.float32``.

    Examples:
        >>> import torch
        >>> site_dtype(torch.zeros(1, dtype=torch.float64))
        torch.float64
        >>> site_dtype(torch.zeros(1, dtype=torch.bfloat16))
        torch.float32
    """
    return torch.promote_types(tensor.dtype, torch.float32)


# Models above this float32 parameter byte size stay in float32 on CPU (#13472).
# At 4 GiB in float32 (~1B parameters), casting to float64 takes 8 GiB (~12 GiB peak during
# .to()), which fits on a 16 GB CI runner. Larger models (Qwen2.5-1.5B at 6.2 GiB, Qwen2.5-3B
# at 12.4 GiB) exceed 16 GB in float64 and thrash swap or fail when streamed.
FLOAT64_MAX_BYTES = 4 * 2**30


def _param_bytes(model) -> int:
    """Return total byte size of ``model``'s parameters.

    Args:
        model: Loaded language model exposing ``parameters()``.

    Returns:
        Sum of ``numel() * element_size()`` across every parameter tensor.
    """
    return sum(p.numel() * p.element_size() for p in model.parameters())


def default_attribution_dtype(runner) -> str:
    """Return the default dtype name for ``Graph`` on ``runner`` (#9162, #13472).

    Unstreamed float32 CPU runners with weights up to :data:`FLOAT64_MAX_BYTES` use
    ``"float64"``. CUDA, MPS, streamed and larger CPU runners keep their own weight dtype.

    Args:
        runner: Hook runner holding the loaded model.

    Returns:
        Torch dtype name such as ``"float64"`` or ``"float32"``.

    Examples:
        >>> from types import SimpleNamespace
        >>> import torch
        >>> param = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
        >>> model = SimpleNamespace(parameters=lambda: iter([param]))
        >>> default_attribution_dtype(SimpleNamespace(device=torch.device("cpu"), model=model))
        'float64'
    """
    from openinterpretability.harness.memory import is_streamed

    dtype = _model_dtype(runner)
    if (
        runner.device.type == "cpu"
        and dtype == torch.float32
        and not is_streamed(runner.model)
        and _param_bytes(runner.model) <= FLOAT64_MAX_BYTES
    ):
        return "float64"
    return str(dtype).removeprefix("torch.")


def parse_dtype(name: str) -> torch.dtype:
    """Resolve a torch floating-point dtype ``name`` such as ``"float64"``.

    Args:
        name: Torch dtype attribute name without the ``torch.`` prefix.

    Returns:
        The matching floating-point :class:`torch.dtype`.

    Raises:
        ValueError: When ``name`` is not a floating-point :class:`torch.dtype`.

    Examples:
        >>> parse_dtype("float64")
        torch.float64
    """
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"unsupported attribution dtype: {name!r}")
    return dtype


def _graph_target(device: torch.device, requested: torch.dtype) -> tuple[torch.device, torch.dtype]:
    """Return the ``(device, dtype)`` pair used to run ``Graph``.

    MPS does not support float64, so a float64 attribution pass on MPS runs on the CPU.

    Args:
        device: The runner's current device.
        requested: The target dtype for ``Graph``.

    Returns:
        The ``(device, dtype)`` pair for ``runner.model.to``.
    """
    if requested == torch.float64 and device.type == "mps":
        return torch.device("cpu"), requested
    return device, requested


@contextmanager
def in_attribution_dtype(runner, dtype: torch.dtype) -> Iterator[None]:
    """Cast ``runner.model`` to ``dtype`` for ``Graph`` and restore it on exit.

    Args:
        runner: Hook runner holding the loaded model.
        dtype: Target floating-point dtype for the attribution pass.

    Yields:
        Nothing. The model returns to its original device and dtype when the block ends.

    Raises:
        ValueError: When casting a streamed model to another dtype.

    Examples:
        >>> from types import SimpleNamespace
        >>> import torch
        >>> model = torch.nn.Linear(2, 2, dtype=torch.float32)
        >>> runner = SimpleNamespace(device=torch.device("cpu"), model=model)
        >>> with in_attribution_dtype(runner, torch.float64):
        ...     inside = model.weight.dtype
        >>> (inside, model.weight.dtype)
        (torch.float64, torch.float32)
    """
    from openinterpretability.harness.memory import is_streamed

    orig_device, orig_dtype = runner.device, _model_dtype(runner)
    target_device, target_dtype = _graph_target(orig_device, dtype)
    if (target_device, target_dtype) == (orig_device, orig_dtype):
        yield
        return
    if is_streamed(runner.model):
        raise ValueError(f"cannot cast a streamed model from {orig_dtype} to {target_dtype}")
    runner.model.to(device=target_device, dtype=target_dtype)
    try:
        yield
    finally:
        runner.model.to(device=orig_device, dtype=orig_dtype)

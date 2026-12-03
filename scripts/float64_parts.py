"""Run part of a model in float64 and the rest in float32 (#4749).

``scripts/float32_sensitivity.py`` uses these to find where float32 rounding enters a
model's activations. :class:`Float64` is a float64 copy of one module. :class:`Float32`
keeps one of its submodules in float32.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from contextlib import contextmanager

import torch
from torch import nn


def module_at(root: nn.Module, path: str) -> nn.Module:
    """The submodule of ``root`` at the dotted ``path`` (digits index a list).

    Args:
        root: The module to start from.
        path: The dotted path, such as ``layers.0.mlp``.
    """
    module = root
    for part in path.split("."):
        if isinstance(module, Float64):
            module = module.inner
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def _cast(value, dtype: torch.dtype):
    """``value`` with each floating tensor in it cast to ``dtype``.

    Args:
        value: A tensor, or a tuple, list or dict that holds tensors.
        dtype: The floating type to cast to.
    """
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, tuple):
        return tuple(_cast(v, dtype) for v in value)
    if isinstance(value, list):
        return [_cast(v, dtype) for v in value]
    if isinstance(value, dict):
        return {k: _cast(v, dtype) for k, v in value.items()}
    return value


class Float32(nn.Module):
    """A module kept in float32 inside a :class:`Float64` copy: it rounds as float32 does."""

    def __init__(self, module: nn.Module):
        """Keep ``module`` as it is.

        Args:
            module: The float32 module to keep.
        """
        super().__init__()
        self.inner = module

    def forward(self, *args, **kwargs):
        """Run the float32 module and return its outputs in float64.

        Args:
            args: The module's positional arguments.
            kwargs: The module's keyword arguments.
        """
        out = self.inner(*_cast(args, torch.float32), **_cast(kwargs, torch.float32))
        return _cast(out, torch.float64)


class Float64(nn.Module):
    """A float64 copy of a module: inputs go up to float64, outputs back to float32.

    Each submodule named in ``keep`` stays in float32 (:class:`Float32`), so the copy
    runs in float64 everywhere else.
    """

    def __init__(self, module: nn.Module, keep: Sequence[str] = ()):
        """Copy ``module`` into float64.

        Args:
            module: The module to copy. It is not changed.
            keep: The names of the copy's submodules that stay in float32.
        """
        super().__init__()
        self.inner = copy.deepcopy(module).double()
        for name in keep:
            setattr(self.inner, name, Float32(getattr(module, name)))
        # A rotary module keeps its frequencies as a buffer that ``double()`` casts;
        # attributes that transformers reads from the original stay visible.
        for name in ("config", "layer_idx", "attention_type"):
            if hasattr(module, name):
                setattr(self, name, getattr(module, name))

    def forward(self, *args, **kwargs):
        """Run the copy in float64 and return its outputs in float32.

        Args:
            args: The module's positional arguments.
            kwargs: The module's keyword arguments.
        """
        out = self.inner(*_cast(args, torch.float64), **_cast(kwargs, torch.float64))
        return _cast(out, torch.float32)


@contextmanager
def in_float64(model: nn.Module, paths: Sequence[str], keep: Sequence[str] = ()):
    """Swap each module at ``paths`` for its :class:`Float64` copy; restore on exit.

    ``keep`` names the submodules of each copy that stay in float32.

    Args:
        model: The model to change.
        paths: The dotted paths of the modules to swap.
        keep: The submodules of each copy that stay in float32.
    """
    swapped = []
    try:
        for path in paths:
            parent_path, _, name = path.rpartition(".")
            parent = module_at(model, parent_path) if parent_path else model
            original = module_at(parent, name)
            setattr(parent, name, Float64(original, keep))
            swapped.append((parent, name, original))
        yield
    finally:
        for parent, name, original in reversed(swapped):
            setattr(parent, name, original)

"""The change that a weight op makes to a parameter, checked before use (#5229, #15110).

:mod:`~openinterpretability.patches.apply` adds it with hooks, and
:func:`~openinterpretability.patches.export.bake` writes it into the weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from openinterpretability.patches.readers import on
from openinterpretability.patches.schema import Op, PatchError

if TYPE_CHECKING:
    from openinterpretability.patches.apply import _Context


def _shaped(tensor: torch.Tensor, shape: tuple[int, ...], op: Op, what: str) -> torch.Tensor:
    """``tensor``, if it has ``shape``. PyTorch would broadcast some wrong shapes (#15110).

    Args:
        tensor: A tensor that a weight operation holds.
        shape: The shape that the edited parameter needs.
        op: The operation, named in the error.
        what: What the tensor is, for the error.

    Raises:
        PatchError: When the shape differs.
    """
    if tuple(tensor.shape) != shape:
        raise PatchError(
            f"{op.type} op {op.op_id!r} on {op.targets[0]}: {what} has shape "
            f"{tuple(tensor.shape)}, and the parameter needs {shape}"
        )
    return tensor


def weight_delta(ctx: _Context, op: Op, target: str) -> torch.Tensor:
    """The change ΔW (or Δb) that a weight edit makes to parameter ``target``.

    Hooks and :func:`~.export.bake` both read it, so both refuse the same bad edits.

    Args:
        ctx: Shared context holding the model graph and tensor loader.
        op: Weight operation specifying the delta form and parameters.
        target: Canonical parameter name being edited.

    Raises:
        PatchError: When a tensor has the wrong shape, or a value of ΔW is not finite.

    Returns:
        ΔW as ``[out, in]``, or Δb as ``[out]``, without the op's ``scale``.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> from openinterpretability.patches.apply import _Context
        >>> model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=16))
        >>> op = Op(op_id="d", type="dense_add", targets=["blocks.0.mlp.b_out"],
        ...         params={"delta": [1.0]})
        >>> weight_delta(_Context(model, {}, 1.0, None), op, "blocks.0.mlp.b_out")
        Traceback (most recent call last):
        ...
        openinterpretability.patches.schema.PatchError: dense_add op 'd' on ...
    """
    delta = _raw_delta(ctx, op, target)
    if not torch.isfinite(delta).all():
        raise PatchError(
            f"{op.type} op {op.op_id!r} on {target}: the change holds values that are not finite"
        )
    return delta


def _raw_delta(ctx: _Context, op: Op, target: str) -> torch.Tensor:
    """ΔW (or Δb) with its shape checked and its values not checked.

    Args:
        ctx: Shared context holding the model graph and tensor loader.
        op: Weight operation specifying the delta form and parameters.
        target: Canonical parameter name being edited.
    """
    p, kind, shape = op.params, op.type, ctx.graph.shape(target)
    if kind == "dense_add":
        return _shaped(ctx.load(p["delta"]), shape, op, "delta")
    if kind == "lowrank_add":
        a, b = ctx.load(p["A"]), ctx.load(p["B"])
        rank = b.shape[-1]
        return _shaped(b, (shape[0], rank), op, "B") @ _shaped(a, (rank, *shape[1:]), op, "A")
    current = ctx.graph.weight(target)
    if kind == "sparse_add":
        delta = torch.zeros_like(current)
        index = [int(i) for i in p["index"]]
        values = on(ctx.load(p["values"]), current)
        if p["axis"] == "row" or current.dim() == 1:
            delta[index] = _shaped(values, (len(index), *shape[1:]), op, "values")
        else:
            delta[:, index] = _shaped(values, (shape[0], len(index)), op, "values")
        return delta
    if kind == "replace":
        return _shaped(on(ctx.load(p["value"]), current), shape, op, "value") - current
    return (float(p["factor"]) - 1.0) * current  # scale

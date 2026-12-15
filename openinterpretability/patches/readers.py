"""Ops that read a hook point and add a term at their target: ``add_head`` and ``table`` (#13278).

:mod:`openinterpretability.patches.apply` installs them. Each one reads the residual
states at its ``input`` hook point. By default, that point is its target. Each one adds its
term at the target, times the op's factor.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from torch import nn

from openinterpretability.patches.graph import PassStack
from openinterpretability.patches.schema import Op

if TYPE_CHECKING:
    from openinterpretability.patches.apply import _Context

HEAD_KEYS = ("W_Q", "W_K", "W_V", "W_O")


def on(tensor: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """``tensor`` on the device of ``like``.

    Args:
        tensor: the tensor to move.
        like: the tensor whose device to use.

    Returns:
        ``tensor``, moved if its device differs.

    Examples:
        >>> on(torch.ones(2), torch.zeros(1)).device.type
        'cpu'
    """
    return tensor.to(like.device)  # pragma: no mutate, equivalent: one device on CPU


def head_term(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """One causal attention head on ``x`` (``[batch, positions, d]``), after a layer norm.

    The layer norm has no affine terms. The output is ``W_O`` times the attention-weighted
    values, ``[batch, positions, d_model]``. A position attends to itself and to the
    positions before it, so right padding never reaches a real position.

    Args:
        x: The residual states that the head reads.
        w: ``W_Q``, ``W_K`` and ``W_V`` (``[d_head, d]``) and ``W_O`` (``[d_model, d_head]``).

    Returns:
        The head's output.

    Examples:
        >>> x = torch.randn(1, 3, 4)
        >>> w = {k: torch.zeros(2, 4) for k in ("W_Q", "W_K", "W_V")} | {"W_O": torch.zeros(4, 2)}
        >>> head_term(x, w).abs().sum().item()
        0.0
    """
    x = nn.functional.layer_norm(x, x.shape[-1:])
    q, k, v = (x @ w[name].t() for name in ("W_Q", "W_K", "W_V"))
    scores = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
    n = x.shape[-2]
    future = torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1)
    pattern = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return (pattern @ v) @ w["W_O"].t()


def _install(ctx: _Context, ref: str, op: Op, term: Callable[[torch.Tensor], torch.Tensor]) -> None:
    """Add ``term(x)`` at the op's target, where ``x`` is the state at its ``input`` point.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The operation, with one target.
        term: Gives the term to add from the float32 input states.
    """
    (target,) = op.targets
    source = op.params.get("input", target)
    seen = PassStack()  # per thread (#10165)
    if source != target:
        ctx.at(source, seen.push)

    def add(out: torch.Tensor) -> torch.Tensor:
        """Add the op's scaled term to ``out``.

        Args:
            out: Base tensor at ``target``.
        """
        value = term((seen.pop() if seen else out).float())
        return out + (ctx.factor(op, ref, value) * value).to(out.dtype)

    ctx.at(target, add)


def add_head(ctx: _Context, ref: str, op: Op) -> None:
    """An added attention head: it reads ``input`` and adds its output at the target.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``add_head`` operation.
    """
    w = {k: ctx.load(op.params[k]) for k in HEAD_KEYS}
    _install(ctx, ref, op, lambda x: head_term(x, {k: on(v, x) for k, v in w.items()}))


def memory(ctx: _Context, ref: str, op: Op) -> None:
    """Install a ``table`` op: a key → value memory beside the model (GRACE's codebook).

    ``params``: ``keys`` ``[n, d]``, ``values`` ``[n, d_model]``, ``radius`` (a cosine) and
    ``input`` (the hook point that the keys match, by default the target). At each
    position the nearest key by cosine is found. When its cosine is above ``radius``, that
    key's value is added at the target, times the op's factor.

    Args:
        ctx: Shared hook context for the active patch chain.
        ref: Full ``<patch-id>:<op-id>`` ref of ``op``.
        op: The ``table`` operation.
    """
    p = op.params
    keys = nn.functional.normalize(ctx.load(p["keys"]), dim=-1)
    values, radius = ctx.load(p["values"]), float(p["radius"])

    def term(x: torch.Tensor) -> torch.Tensor:
        """The value of the nearest key, where it is near enough, else zero.

        Args:
            x: The input states.
        """
        best, index = (nn.functional.normalize(x, dim=-1) @ on(keys, x).t()).max(dim=-1)
        return on(values, x)[index] * (best > radius).unsqueeze(-1).float()

    _install(ctx, ref, op, term)

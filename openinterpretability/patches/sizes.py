"""How large each weight edit of a patch is, for ``patch check`` (#15110)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from openinterpretability.patches.apply import _Context
from openinterpretability.patches.deltas import weight_delta
from openinterpretability.patches.schema import OP_TYPES, Op


@torch.no_grad()
def weight_sizes(model: nn.Module, ops: Sequence[tuple[str, Op]],
                 root: Path | None = None) -> list[tuple[str, str, int, float]]:  # fmt: skip
    """The size of each weight op's edit, as its rank and its norm relative to the parameter.

    These are information for a reader, not a limit (#15110). A gate and the patch's strength
    are not counted. An edit with the wrong shape or a value that is not finite raises
    :class:`~.schema.PatchError`.

    Args:
        model: Loaded Hugging Face model that the patch edits.
        ops: Replayed ``(ref, op)`` sequence. Ops that are not weight edits are left out.
        root: Optional tensor store directory for loading blob references.

    Returns:
        One ``(ref, target, rank, norm)`` for each weight op. ``norm`` is the Frobenius norm
        ‖scale·ΔW‖ / ‖W‖, and it is infinite when the parameter is all zeros or is a bias
        that the model does not have. The rank of a bias edit is 1, or 0 when it changes nothing.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=16))
        >>> op = Op(op_id="s", type="scale", targets=["blocks.0.mlp.W_in"],
        ...         params={"factor": 1.5})
        >>> [(ref, target, rank, round(norm, 3))
        ...  for ref, target, rank, norm in weight_sizes(model, [("p:s", op)])]
        [('p:s', 'blocks.0.mlp.W_in', 8, 0.5)]
    """
    ctx = _Context(model, {}, 1.0, root)
    sizes = []
    for ref, op in ops:
        if OP_TYPES[op.type].family != "weight":
            continue
        (target,) = op.targets
        edit = float(op.params.get("scale", 1.0)) * weight_delta(ctx, op, target)
        rank = int(torch.linalg.matrix_rank(edit if edit.dim() == 2 else edit[None]))
        current = getattr(*ctx.graph.parameter(target))
        whole = 0.0 if current is None else float(current.float().norm())
        sizes.append((ref, target, rank, float(edit.norm()) / whole if whole else math.inf))
    return sizes

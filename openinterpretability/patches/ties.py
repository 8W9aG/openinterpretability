"""The ``ties`` merge rule: trim, elect a sign, and average what agrees (issue #5298).

TIES-Merging (``docs/literature/ties-merging.md``) works on whole weight changes. So each
parent's weight ops become one full change for each parameter first, and low-rank factors are
never merged factor by factor. The merge patch then drops these ops and adds the result as
``dense_add`` ops. Replaying it needs no other rule, and reverting it is exact.

Only weight ops merge this way. The parents' other ops all stay, as in an ``additive`` merge.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn

from openinterpretability.patches.apply import _Context
from openinterpretability.patches.deltas import weight_delta
from openinterpretability.patches.history import Lookup, ancestors, replay
from openinterpretability.patches.schema import OP_TYPES, Op, Patch, PatchError
from openinterpretability.patches.tensors import put_tensor

Deltas = dict[str, torch.Tensor]  # a parent's change of each parameter


def trimmed(deltas: Deltas, keep: float) -> Deltas:
    """The largest changes of one parent, and zero elsewhere.

    The share counts only the entries that the parent changes. A patch edits few of them, so
    a share of every entry could keep the whole patch, or none of what matters.

    Args:
        deltas: The parent's change of each parameter.
        keep: The share of the changed entries to keep, over all its parameters together.

    Returns:
        The changes, with the smallest entries set to zero.

    Examples:
        >>> trimmed({"w": torch.tensor([3.0, -1.0, 0.0, 2.0])}, 0.5)["w"].tolist()
        [3.0, 0.0, 0.0, 2.0]
    """
    sizes = torch.cat([d.abs().flatten() for d in deltas.values()] or [torch.zeros(0)])
    sizes = sizes[sizes > 0]
    if keep >= 1 or not len(sizes):
        return deltas
    least = sizes.topk(math.ceil(keep * len(sizes))).values[-1]
    return {name: torch.where(d.abs() >= least, d, 0.0) for name, d in deltas.items()}


def disjoint_mean(changes: Sequence[torch.Tensor]) -> torch.Tensor:
    """For each entry, the mean of the changes that have the elected sign.

    The elected sign is the sign of the sum. A zero is no change, so it is not counted.

    Args:
        changes: The parents' changes of one parameter, all of one shape.

    Returns:
        The merged change. It is zero where the changes cancel exactly.

    Examples:
        >>> disjoint_mean([torch.tensor([1.0, 3.0]), torch.tensor([3.0, -1.0])]).tolist()
        [2.0, 3.0]
    """
    stacked = torch.stack(list(changes))
    agree = stacked * stacked.sum(0).sign() > 0
    return (stacked * agree).sum(0) / agree.sum(0).clamp(min=1)


@torch.no_grad()
def ties_ops(model: nn.Module, parents: Sequence[str], lookup: Lookup, keep: float = 1.0,
             scale: float = 1.0, root: Path | None = None) -> list[Op]:  # fmt: skip
    """The ops that a ``ties`` merge of ``parents`` holds (:func:`~.history.merge`).

    Args:
        model: The base model, which gives each parameter's shape and its base values.
        parents: The merge's parent patch ids.
        lookup: Callback that loads a patch record by id.
        keep: The share of each parent's changed entries to keep (:func:`trimmed`).
        scale: The factor of the merged change, λ in the paper.
        root: Tensor store directory, or None for the default store.

    Returns:
        A ``drop`` op that names the parents' weight ops, then one ``dense_add`` op for each
        parameter. No ops when no parent has a weight op of its own.

    Raises:
        PatchError: ``keep`` is not a share, or a parent has a gated weight op, whose change
            depends on the input.

    Examples:
        >>> from transformers import GPT2Config, GPT2LMHeadModel
        >>> model = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=4, n_head=1, vocab_size=8))
        >>> a, b = (Patch(base="m@r", message={"n": n}).sealed() for n in (1, 2))
        >>> ties_ops(model, [a.id, b.id], {a.id: a, b.id: b}.__getitem__)
        []
    """
    if not 0 < keep <= 1:
        raise PatchError(f"keep must be above 0 and at most 1, not {keep:g}")
    held = [{p.id for p in ancestors(q, lookup)} for q in parents]
    shared = set.intersection(*held)
    ctx = _Context(model, {}, 1.0, root)

    def own(tip: str, find: Lookup = lookup) -> list[tuple[str, Op]]:
        """The weight ops of ``tip`` that are not common history.

        Args:
            tip: The patch to replay.
            find: Callback that loads a patch record by id.
        """
        weight = [(r, op) for r, op in replay(tip, find) if OP_TYPES[op.type].family == "weight"]
        return [(r, op) for r, op in weight if r.partition(":")[0] not in shared]

    sides = []
    for parent in parents:
        side: Deltas = {}
        for name, op in own(parent):
            if op.gate is not None:
                raise PatchError(f"a ties merge can't hold the gated weight op {name}")
            (target,) = op.targets
            delta = float(op.params.get("scale", 1.0)) * weight_delta(ctx, op, target)
            side[target] = side[target] + delta if target in side else delta
        sides.append(trimmed(side, keep))
    # An op that one parent drops is not in the merged history, so it can't be dropped again.
    joined = Patch(base=lookup(parents[0]).base, parents=list(parents)).sealed()
    live = own(joined.id, lambda i: joined if i == joined.id else lookup(i))
    ops = [Op(op_id="ties-drop", type="drop", targets=[r for r, _ in live])] if live else []
    for i, target in enumerate(sorted({t for side in sides for t in side})):
        merged = scale * disjoint_mean([side[target] for side in sides if target in side])
        ops.append(Op(op_id=f"ties-{i}", type="dense_add", targets=[target],
                      params={"delta": put_tensor(merged, root)}))  # fmt: skip
    return ops

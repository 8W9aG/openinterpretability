"""Merge rules that rescale the parents' changes: ``mean`` and ``weighted`` (issue #5298).

``mean`` is a model soup. ``weighted`` is task arithmetic (``docs/literature/task-arithmetic.md``),
with one factor for each parent:

- ``0.4, 0.4`` is a scaled sum.
- ``1, -1`` takes the second parent's change away.
- ``1, -1, 1`` is the analogy A - B + C.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from openinterpretability.patches.schema import Op, PatchError

RESCALING = ("mean", "weighted")  # the resolutions that replay applies here
# A share of a mask or of a probability: a negative one has no meaning.
SHARES = ("reroute", "datastore")


def parent_weights(message: dict[str, Any], parents: int) -> list[float]:
    """The factor of each parent's change, from a merge's message.

    Args:
        message: The merge's message, with ``resolution`` in :data:`RESCALING`.
        parents: How many parents the merge has.

    Returns:
        One factor for each parent.

    Raises:
        PatchError: A ``weighted`` merge does not give one finite factor for each parent.

    Examples:
        >>> parent_weights({"resolution": "mean"}, 2)
        [0.5, 0.5]
        >>> parent_weights({"resolution": "weighted", "weights": [1, -1]}, 2)
        [1.0, -1.0]
    """
    if message["resolution"] == "mean":
        return [1 / parents] * parents
    weights = [float(w) for w in message.get("weights", [])]
    if len(weights) != parents or not all(math.isfinite(w) for w in weights):
        raise PatchError(f"a weighted merge of {parents} parents needs {parents} finite weights")
    return weights


def rescaled(ops: list[tuple[str, Op]], held: list[set[str]],
             weights: Sequence[float]) -> list[tuple[str, Op]]:  # fmt: skip
    """``ops`` with each parent's change from the common history times its weight.

    An op that every parent holds is common history and keeps its scale. An op that only
    some parents hold has its ``scale`` multiplied by the sum of these parents' weights. A
    gate is not scaled: it chooses where an edit applies, and does not make an edit.

    Args:
        ops: Replayed ``(ref, op)`` entries from the ancestors that come before the merge.
        held: For each parent, the ids of the patches in its ancestry, itself included.
        weights: The factor of each parent.

    Returns:
        The entries, with the scale of each partly held op changed.

    Raises:
        PatchError: The factor of a ``reroute`` or ``datastore`` op is negative.

    Examples:
        >>> op = Op(op_id="d", type="dense_add", targets=["w"], params={"delta": "t"})
        >>> rescaled([("a:d", op)], [{"a"}, {"b"}], [0.5, 0.5])[0][1].params["scale"]
        0.5
    """
    out = []
    for name, op in ops:
        owner = name.partition(":")[0]  # pragma: no mutate, equivalent: one colon in a ref
        mine = [w for w, ids in zip(weights, held, strict=True) if owner in ids]
        if op.type == "gate" or len(mine) in (0, len(held)):
            out.append((name, op))
            continue
        factor = sum(mine)
        if factor < 0 and op.type in SHARES:
            raise PatchError(f"{name} is a {op.type} op, which can't have the weight {factor:g}")
        scale = float(op.params.get("scale", 1.0)) * factor
        out.append((name, op.model_copy(update={"params": {**op.params, "scale": scale}})))
    return out

"""The ``mean`` merge rule: a model soup of the parents' changes (issue #5298)."""

from __future__ import annotations

from openinterpretability.patches.schema import Op


def averaged(ops: list[tuple[str, Op]], held: list[set[str]]) -> list[tuple[str, Op]]:
    """``ops`` with the changes of a merge's parents averaged, as a model soup does.

    An op that every parent holds is common history and keeps its scale. An op that only
    some of the k parents hold has its ``scale`` multiplied by (parents that hold it) / k.
    So the merge adds the mean of the parents' changes from the common ancestor, not their sum.
    A gate is not scaled: it chooses where an edit applies, and does not make an edit.

    Args:
        ops: Replayed ``(ref, op)`` entries from the ancestors that come before the merge.
        held: For each parent, the ids of the patches in its ancestry, itself included.

    Returns:
        The entries, with the scale of each partly held op changed.

    Examples:
        >>> op = Op(op_id="d", type="dense_add", targets=["w"], params={"delta": "t"})
        >>> averaged([("a:d", op)], [{"a"}, {"b"}])[0][1].params["scale"]
        0.5
    """
    out = []
    for name, op in ops:
        owner = name.partition(":")[0]  # pragma: no mutate, equivalent: one colon in a ref
        count = sum(owner in ids for ids in held)
        if op.type == "gate" or count in (0, len(held)):
            out.append((name, op))
            continue
        scale = float(op.params.get("scale", 1.0)) * count / len(held)
        out.append((name, op.model_copy(update={"params": {**op.params, "scale": scale}})))
    return out

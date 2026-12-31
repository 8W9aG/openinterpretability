"""Find the heads and neurons that a patch's weight edits change (issue #15079).

Sealing a patch (:meth:`.store.PatchStore.write`) calls :func:`write_units`. The command
``open-interpretability patch units`` does it for a stored patch. The record and its rule are
in :mod:`openinterpretability.core.analysis.patch_units`.

The size of a unit's change is the norm of the change to its own weights. These are its row
of the matrix that reads the residual stream, or its columns of the one that writes to it. It
includes the op's ``scale``. It does not include a gate, which changes with the input.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from openinterpretability.core.analysis.patch_units import (
    NEURON_SHARE,
    ChangedUnit,
    OpUnits,
    PatchUnits,
    units_path,
)
from openinterpretability.patches.history import Lookup, replay
from openinterpretability.patches.names import parse
from openinterpretability.patches.schema import ENCODING, Op, Patch

if TYPE_CHECKING:
    import torch

# The matrices whose units can be told apart: the unit, and the axis that counts it.
UNIT_AXES: dict[str, tuple[Literal["head", "neuron"], int]] = {
    "mlp.W_in": ("neuron", 0),
    "mlp.W_gate": ("neuron", 0),
    "mlp.W_out": ("neuron", 1),
    "attn.W_O": ("head", 1),
}
# The edits whose change is in the patch. The change of `replace` and `scale` also depends on
# the base model's weights, and sealing a patch loads no model.
RESOLVED_TYPES = ("lowrank_add", "dense_add", "sparse_add")


def resolvable(op: Op) -> bool:
    """Whether the units that ``op`` changes can be found from its own tensors.

    Args:
        op: An op of a patch.

    Returns:
        True for an additive edit of a matrix in :data:`UNIT_AXES`.

    Examples:
        >>> edit = {"op_id": "e", "targets": ["blocks.0.attn.W_O"]}
        >>> resolvable(Op(**edit, type="lowrank_add", params={"A": 1, "B": 1}))
        True
        >>> resolvable(Op(**edit, type="scale", params={"factor": 0}))
        False
    """
    return op.type in RESOLVED_TYPES and all(parse(t).part in UNIT_AXES for t in op.targets)


def _line_squares(op: Op, axis: int, width: int, root: Path | None) -> torch.Tensor:
    """The squared norm of the change to each line of the matrix along ``axis``.

    Args:
        op: A :func:`resolvable` op.
        axis: 0 for the rows, 1 for the columns.
        width: The number of lines, for a sparse edit, which holds only some of them.
        root: Tensor store directory, or None for the default store.
    """
    import torch

    from openinterpretability.patches.tensors import load

    if op.type != "sparse_add":
        delta = (load(op.params["B"], root) @ load(op.params["A"], root)
                 if op.type == "lowrank_add" else load(op.params["delta"], root))  # fmt: skip
        return delta.square().sum(1 - axis)
    squares = load(op.params["values"], root).square().sum(1 - axis)
    if (op.params["axis"] == "row") != (axis == 0):
        return squares  # the edit holds whole lines of the other axis, so every unit is here
    lines = torch.zeros(width)
    lines[[int(i) for i in op.params["index"]]] = squares
    return lines


def op_units(ref: str, op: Op, heads: int, width: int, d_model: int,
             root: Path | None = None) -> OpUnits:  # fmt: skip
    """The units that one op changes.

    Args:
        ref: The op's full reference.
        op: A :func:`resolvable` op.
        heads: The attention heads of each layer.
        width: The neurons of each layer.
        d_model: The width of the residual stream.
        root: Tensor store directory, or None for the default store.

    Returns:
        The changed units, largest change first.

    Examples:
        >>> op = Op(op_id="e", type="dense_add", targets=["blocks.0.attn.W_O"],
        ...         params={"delta": [[0.0, 0.0, 3.0, 0.0], [0.0, 0.0, 0.0, 4.0]]})
        >>> found = op_units("p:e", op, heads=2, width=8, d_model=4)
        >>> found.touched, found.changed
        (1, [ChangedUnit(index=1, size=5.0)])
    """
    unit, axis = UNIT_AXES[parse(op.targets[0]).part]
    squares = _line_squares(op, axis, width if unit == "neuron" else d_model, root)
    if unit == "head":  # each head has an equal run of W_O's columns
        squares = squares.reshape(heads, -1).sum(1)
    sizes = (squares.sqrt() * abs(float(op.params.get("scale", 1.0)))).tolist()
    least = NEURON_SHARE * max(sizes) if unit == "neuron" else 0.0
    listed = sorted((i for i, s in enumerate(sizes) if s > 0 and s >= least),
                    key=lambda i: (-sizes[i], i))  # fmt: skip
    return OpUnits(op=ref, unit=unit, total=len(sizes), touched=sum(s > 0 for s in sizes),
                   changed=[ChangedUnit(index=i, size=float(f"{sizes[i]:.4g}"))
                            for i in listed])  # fmt: skip


def patch_units(patch: Patch, lookup: Lookup, config: dict,
                root: Path | None = None) -> PatchUnits | None:  # fmt: skip
    """The summary of one patch, with its ancestors' ops.

    A tensor that is in no store gives the ``ValueError`` of :func:`op_units`.

    Args:
        patch: A sealed patch.
        lookup: Reads an ancestor by its id.
        config: The base model's ``config.json``.
        root: Tensor store directory, or None for the default store.

    Returns:
        The summary, or None when ``config`` doesn't give the model's size.

    Examples:
        >>> patch = Patch(base="m@r").sealed()
        >>> config = {"num_hidden_layers": 2, "num_attention_heads": 4,
        ...           "hidden_size": 8, "intermediate_size": 32}
        >>> patch_units(patch, {}.__getitem__, config).heads
        4
        >>> patch_units(patch, {}.__getitem__, {}) is None
        True
    """
    from openinterpretability.planning.planner_models import config_dims, config_heads

    dims, heads = config_dims(config), config_heads(config)
    d_model = config.get("hidden_size") or config.get("n_embd")
    if dims is None or heads is None or d_model is None:
        return None
    ops = replay(patch.id, lambda i: patch if i == patch.id else lookup(i))
    return PatchUnits(patch=patch.id, layers=dims[0], heads=heads[1], neurons=dims[1],
                      ops=[op_units(ref, op, heads[1], dims[1], d_model, root)
                           for ref, op in ops if resolvable(op)])  # fmt: skip


def write_units(wiki_dir: Path | str, slug: str, patch: Patch, lookup: Lookup,
                download: bool = False) -> Path | None:  # fmt: skip
    """Write the summary of a patch, or write nothing when it can't be found here.

    Args:
        wiki_dir: Root wiki directory.
        slug: The base model's folder name.
        patch: The sealed patch.
        lookup: Reads an ancestor by its id.
        download: Whether to fetch the model's ``config.json`` when it isn't cached.

    Returns:
        The summary's path. None when the model's config or a tensor isn't available.
        ``open-interpretability check`` then names the command to run.

    Examples:
        >>> patch = Patch(base="no-such-model@r").sealed()
        >>> write_units("wiki", "no-such-model", patch, {}.__getitem__) is None
        True
    """
    from openinterpretability.planning.planner_models import model_config

    config = model_config(patch.base.partition("@")[0], download)
    if config is None:
        return None
    try:
        found = patch_units(patch, lookup, config)
    except ValueError:  # a tensor that no store holds
        return None
    if found is None:
        return None
    path = units_path(wiki_dir, slug, patch.id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(found.model_dump_json(indent=1) + "\n", encoding=ENCODING)
    return path

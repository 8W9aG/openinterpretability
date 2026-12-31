"""What a patch changes in its base model, in words that a page can show (#15079).

Each operation of a patch becomes one :class:`Change`. A change says whether the operation
adds, edits or removes a part, or is a gate. It also says where the part is and which heads or
neurons it changes. The patch page's table and its diagram
(:mod:`openinterpretability.builder.figures.patch_diagram`) both show these changes, so they can't
disagree.

Nothing here reads a tensor. The units of a weight edit come from the patch's stored summary
(:mod:`openinterpretability.core.analysis.patch_units`). With no summary the change says
that its units
are not resolved, and never that the whole matrix changed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from openinterpretability.core.analysis.patch_units import OpUnits
from openinterpretability.patches.history import ancestors, qualified
from openinterpretability.patches.history import replay as replay
from openinterpretability.patches.names import Name, parse
from openinterpretability.patches.schema import OP_TYPES, Op, Patch, PatchError, ref

ADDED, EDITED, REMOVED, GATE, UNKNOWN = "added", "edited", "removed", "gate", "unknown"
UNRESOLVED = "units not resolved"
HERE = "this patch"  # the source of a merge's own changes

# What an op that adds a part adds. An op type with no entry is named by its type.
_PARTS = {
    "add_neurons": "neurons",
    "add_head": "an attention head",
    "add_layer": "an MLP layer",
    "table": "a memory table",
    "datastore": "a datastore of next tokens",
    "compiled": "a compiled module",
    "steer": "a steering vector",
}
# The ops that edit what flows between the parts.
_FLOW = {"reft": "edits the state in a subspace", "reroute": "weakens attention edges"}
_ADDING = ("memory", "compiled")  # the families whose every op adds a part


@dataclass(frozen=True)
class UnitLink:
    """One changed head or neuron: its name, the size of its change, and its page."""

    index: int
    label: str
    size: float | None = None
    href: str | None = None  # None when the unit has no page


@dataclass(frozen=True)
class Change:
    """What one operation does to the model."""

    ref: str  # the op's full reference, "<patch id>:<op id>"
    type: str
    kind: str  # ADDED, EDITED, REMOVED, GATE or UNKNOWN
    what: str  # a short name of the part
    layer: int | None = None
    part: str = ""  # the canonical name with no layer, such as "mlp.W_out"
    where: str = ""  # the op's targets, as the record gives them
    units: tuple[UnitLink, ...] = ()
    unit: str | None = None  # "head" or "neuron" when the units are known
    total: int = 0
    touched: int = 0
    unresolved: bool = False  # a weight edit whose units are not known
    gate: str | None = None
    children: tuple[str, ...] = ()  # the gates that a composite gate combines
    sources: tuple[str, ...] = ()  # the parents that a merge has this change from
    inherited: bool = False  # a gate of a parent, shown because a new op uses it

    @property
    def op_id(self) -> str:
        """The operation's name in its own patch.

        Examples:
            >>> Change("abc:edit", "scale", EDITED, "weights").op_id
            'edit'
        """
        return self.ref.partition(":")[2]

    @property
    def box(self) -> str | None:
        """``"attn"`` or ``"mlp"`` when the change is inside that part of a layer, else None.

        Examples:
            >>> Change("a:e", "scale", EDITED, "w", layer=1, part="mlp.W_out").box
            'mlp'
            >>> Change("a:e", "steer", ADDED, "v", layer=1, part="mlp.hook_out").box
        """
        head = self.part.partition(".")[0]
        inside = self.kind in (EDITED, REMOVED) and self.layer is not None
        return head if inside and head in ("attn", "mlp") else None

    @property
    def count(self) -> str:
        """The number of listed units, such as ``4 of 2,048 neurons``, or "" for none.

        Examples:
            >>> u = UnitLink(3, "L0/H3")
            >>> Change("a:e", "scale", EDITED, "w", units=(u,), unit="head", total=8).count
            '1 of 8 heads'
            >>> Change("a:e", "scale", EDITED, "w", unresolved=True).count
            'units not resolved'
        """
        if self.unresolved:
            return UNRESOLVED
        if self.unit is None or not self.total:
            return ""
        return f"{len(self.units):,} of {self.total:,} {self.unit}s"


@dataclass
class Scope:
    """What turns an op into a change: the units of each op, and how to link a unit's page."""

    units: Mapping[str, OpUnits] = field(default_factory=dict)  # by the op's full reference
    href: Callable[[str, int, int], str | None] | None = None

    def link(self, unit: str, layer: int, index: int, size: float | None = None) -> UnitLink:
        """One unit, with its page when it has one.

        Args:
            unit: ``"head"`` or ``"neuron"``.
            layer: The unit's layer.
            index: Its index in the layer.
            size: The size of the change to its weights.

        Returns:
            The unit's link.

        Examples:
            >>> Scope().link("head", 1, 3).label
            'L1/H3'
        """
        mark = "H" if unit == "head" else "N"
        page = self.href(unit, layer, index) if self.href else None
        return UnitLink(index, f"L{layer}/{mark}{index}", size, page)


def _name(op: Op) -> Name:
    """Where an op acts. A name with no part when it has no target that can be parsed.

    Args:
        op: The operation.
    """
    try:
        return parse(op.targets[0])
    except (IndexError, PatchError):
        return Name(None, "")


def describe(op_ref: str, op: Op, scope: Scope) -> Change:
    """The change that one operation makes to the model.

    Args:
        op_ref: The op's full reference.
        op: The operation, with its gate names as full references.
        scope: The known units and the unit pages.

    Returns:
        The change. An op of an unknown type, or of a type with no drawing, gives a change of
        kind :data:`UNKNOWN`, which the page labels.

    Examples:
        >>> op = Op(op_id="s", type="scale", targets=["blocks.1.mlp.W_out"],
        ...         params={"factor": 0.5})
        >>> c = describe("a:s", op, Scope())
        >>> c.kind, c.what, c.count
        ('edited', 'scales the weights', 'units not resolved')
        >>> describe("a:x", Op.model_construct(op_id="x", type="warp", targets=[], params={},
        ...                                    gate=None), Scope()).kind
        'unknown'
    """
    name, family = _name(op), getattr(OP_TYPES.get(op.type), "family", None)
    base = Change(op_ref, op.type, UNKNOWN, f"unknown operation “{op.type}”", name.layer, name.part,
                  ", ".join(op.targets), gate=op.gate)  # fmt: skip
    if family == "weight":
        return _weights(base, op, scope)
    if family == "gate":
        function = op.params["function"]
        kind = str(function.get("kind")).replace("_", " ")
        reads = str(function.get("input") or "")
        at = _name(op.model_copy(update={"targets": [reads]})) if reads else name
        return replace(base, kind=GATE, what=f"gate: {kind}", layer=at.layer, part=at.part,
                       where=reads, children=tuple(function.get("gates", ())))  # fmt: skip
    if op.type in ("prune", "clamp"):
        return _one_unit(base, op, scope)
    if op.type == "add_module":
        return replace(base, kind=ADDED, what=f"a small {op.params['module'].get('kind')} module")
    if op.type in _FLOW:
        return replace(base, kind=EDITED, what=_FLOW[op.type])
    if op.type in _PARTS or family in _ADDING:
        return replace(base, kind=ADDED, what=_PARTS.get(op.type, op.type.replace("_", " ")))
    return base


def _weights(base: Change, op: Op, scope: Scope) -> Change:
    """The change of a weight op, with the heads or neurons that its summary lists.

    Args:
        base: The change's place.
        op: The weight operation.
        scope: The known units and the unit pages.
    """
    what = {"replace": "replaces the weights", "scale": "scales the weights"}.get(
        op.type, "edits the weights"
    )
    found = scope.units.get(base.ref)
    if found is None or base.layer is None:
        return replace(base, kind=EDITED, what=what, unresolved=True)
    layer = base.layer
    links = tuple(scope.link(found.unit, layer, u.index, u.size) for u in found.changed)
    return replace(base, kind=EDITED, what=what, units=links, unit=found.unit, total=found.total,
                   touched=found.touched)  # fmt: skip


def _one_unit(base: Change, op: Op, scope: Scope) -> Change:
    """The change of an op that acts on one unit: a prune removes it, and a clamp fixes it.

    Args:
        base: The change's place.
        op: The ``prune`` or ``clamp`` operation.
        scope: The known units and the unit pages.
    """
    index = int(op.params["index"])
    if op.type == "prune":
        unit, kind = op.params["unit"], REMOVED
        what = f"removes {unit} {index}"
        part = "attn.hook_z" if unit == "head" else "mlp.hook_post"
    else:
        unit, kind, part = "neuron", EDITED, base.part
        what = f"holds unit {index} at {op.params['value']}"
        if part != "mlp.hook_post":  # an index of another hook point is not a neuron
            return replace(base, kind=kind, what=what)
    if base.layer is None:
        return replace(base, kind=kind, what=what)
    return replace(base, kind=kind, what=what, part=part, unit=unit, touched=1,
                   units=(scope.link(unit, base.layer, index),))  # fmt: skip


def _history(op: Op, op_ref: str, before: Mapping[str, Op], scope: Scope) -> list[Change]:
    """The changes that a history op makes to the operations of the parents.

    Args:
        op: A ``set``, ``drop`` or ``order`` operation.
        op_ref: Its full reference.
        before: The operations that the parents install, by full reference.
        scope: The known units and the unit pages.
    """
    if op.type == "order":
        return [Change(op_ref, op.type, EDITED, f"sets the order of {len(op.targets)} operations",
                       where=", ".join(short(t) for t in op.targets))]  # fmt: skip
    drops = op.type == "drop"
    kind, verb = (REMOVED, "takes out") if drops else (EDITED, "changes the settings of")
    changes = []
    for target in op.targets:
        if target in before:
            old = describe(target, before[target], scope)
        else:  # the history is not all here
            old = Change(target, op.type, UNKNOWN, "an operation of an earlier patch")
        noun = {EDITED: f"an edit ({old.what})"}.get(old.kind, old.what)
        changes.append(replace(old, kind=kind, what=f"{verb} {noun}", gate=None, children=(),
                               unresolved=False))  # fmt: skip
    return changes


def short(op_ref: str) -> str:
    """An op's reference with its patch id cut to 12 characters.

    Args:
        op_ref: The full reference.

    Returns:
        The short reference.

    Examples:
        >>> short("0123456789abcdef:edit")
        '0123456789ab:edit'
    """
    patch_id, _, op_id = op_ref.partition(":")
    return f"{patch_id[:12]}:{op_id}"


def _with_gates(changes: list[Change], ops: Mapping[str, Op], scope: Scope) -> list[Change]:
    """``changes``, after the earlier patches' gates that they use.

    Args:
        changes: The changes of one patch.
        ops: Every operation that the parents install, by full reference.
        scope: The known units and the unit pages.
    """
    have, missing = {c.ref for c in changes}, []
    todo = [g for c in changes for g in (c.gate, *c.children) if g]
    while todo:
        name = todo.pop(0)
        if name in have or name not in ops:
            continue
        have.add(name)
        gate = replace(describe(name, ops[name], scope), inherited=True)
        missing.append(gate)
        todo += [g for g in (gate.gate, *gate.children) if g]
    return missing + changes


def own_changes(patch: Patch, before: Mapping[str, Op], scope: Scope) -> list[Change]:
    """The changes that the patch itself records, so the change from its parents.

    Args:
        patch: The patch.
        before: Every operation that its parents install, by full reference.
        scope: The known units and the unit pages.

    Returns:
        One change for each operation, and one for each operation that a history op names.

    Examples:
        >>> op = Op(op_id="d", type="drop", targets=["a:s"])
        >>> old = Op(op_id="s", type="steer", targets=["blocks.0.mlp.hook_out"],
        ...          params={"vector": [1.0]})
        >>> patch = Patch(base="m@r", ops=[op]).sealed()
        >>> [(c.kind, c.what) for c in own_changes(patch, {"a:s": old}, Scope())]
        [('removed', 'takes out a steering vector')]
    """
    changes: list[Change] = []
    for raw in patch.ops:
        op, op_ref = qualified(patch.id, raw), ref(patch.id, raw.op_id)
        kind = OP_TYPES.get(op.type)
        if kind is not None and kind.family == "history":
            changes += _history(op, op_ref, before, scope)
        else:
            changes.append(describe(op_ref, op, scope))
    return _with_gates(changes, before, scope)


def before_of(patch: Patch, lookup: Callable[[str], Patch]) -> dict[str, Op]:
    """Every operation of the patch's ancestors, by full reference, dropped ones included.

    A history that can't be replayed gives a ``PatchError``, and a missing patch gives the
    error of ``lookup``.

    Args:
        patch: The patch.
        lookup: Loads a patch by its id.

    Returns:
        The operations, with each ``set`` of an earlier patch left out.

    Examples:
        >>> before_of(Patch(base="m@r").sealed(), {}.__getitem__)
        {}
    """
    found: dict[str, Op] = {}
    for parent in patch.parents:
        for old in ancestors(parent, lookup):
            for op in old.ops:
                found.setdefault(ref(old.id, op.op_id), qualified(old.id, op))
        found |= dict(replay(parent, lookup))
    return found


def total_changes(patch: Patch, lookup: Callable[[str], Patch], scope: Scope) -> list[Change]:
    """Every change that applying the patch makes to the base model.

    A history that can't be replayed gives a ``PatchError``, and a missing patch gives the
    error of ``lookup``.

    For a merge, each change names the parents that it comes from, and the operations that
    the merge takes out or retunes are listed too.

    Args:
        patch: The patch.
        lookup: Loads a patch by its id.
        scope: The known units and the unit pages.

    Returns:
        The changes, in the order in which they apply.

    Examples:
        >>> op = Op(op_id="s", type="steer", targets=["blocks.0.mlp.hook_out"],
        ...         params={"vector": [1.0]})
        >>> p = Patch(base="m@r", ops=[op]).sealed()
        >>> [c.kind for c in total_changes(p, {p.id: p}.__getitem__, Scope())]
        ['added']
    """
    changes = [describe(name, op, scope) for name, op in replay(patch.id, lookup)]
    if len(patch.parents) < 2:
        return changes
    held = {parent: {name for name, _ in replay(parent, lookup)} for parent in patch.parents}
    changes = [replace(c, sources=_sources(c.ref, held)) for c in changes]
    live = {c.ref: c for c in changes}
    own = own_changes(patch, before_of(patch, lookup), scope)
    edits = [c for c in own if c.ref not in live or live[c.ref].what != c.what]
    return changes + [replace(c, sources=(HERE,)) for c in edits if not c.inherited]


def _sources(op_ref: str, held: Mapping[str, Iterable[str]]) -> tuple[str, ...]:
    """The parents that hold an operation, or :data:`HERE` when the merge adds it.

    Args:
        op_ref: The op's full reference.
        held: The references that each parent installs, by the parent's id.
    """
    return tuple(parent for parent, refs in held.items() if op_ref in refs) or (HERE,)


def tally(changes: Sequence[Change]) -> str:
    """The number of changes of each kind, in words.

    Args:
        changes: The changes of one view.

    Returns:
        A phrase such as ``2 edits and 1 gate``, or ``no change``.

    Examples:
        >>> e = Change("a:e", "scale", EDITED, "w")
        >>> tally([e, e, Change("a:g", "gate", GATE, "gate")])
        '2 edits and 1 gate'
        >>> tally([])
        'no change'
    """
    nouns = {ADDED: "addition", EDITED: "edit", REMOVED: "removal", GATE: "gate",
             UNKNOWN: "unknown operation"}  # fmt: skip
    parts = []
    for kind, noun in nouns.items():
        n = sum(c.kind == kind and not c.inherited for c in changes)
        if n:
            parts.append(f"{n} {noun}{'' if n == 1 else 's'}")
    if not parts:
        return "no change"
    return " and ".join(filter(None, [", ".join(parts[:-1]), parts[-1]]))

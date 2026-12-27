"""Patch history: replay, log, diff, merges, reverts and rebases (issue #5229).

Patches form a directed acyclic graph through ``parents``, as git commits do. Applying a
patch replays every ancestor from the base, in topological order (:func:`replay`). So a
revert only drops ops from the replayed history, and it is exact for every op type.

A merge is never trusted from its parents' evidence. :func:`conflicts` finds what blocks it,
and :func:`merge` refuses a parameter or order conflict that the merge doesn't resolve.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from openinterpretability.patches.mean import RESCALING, parent_weights, rescaled
from openinterpretability.patches.schema import OP_TYPES, Op, Patch, PatchError, ref

Lookup = Callable[[str], Patch]
RESOLUTIONS = ("additive", "mean", "weighted", "ties")  # the merge strategies


def ancestors(patch_id: str, lookup: Lookup) -> list[Patch]:
    """The patch and all its ancestors, parents before children (a topological order).

    Args:
        patch_id: Content hash of the tip patch whose ancestry to walk.
        lookup: Callback that loads a patch record by id.

    Returns:
        Ancestor patches ordered with parents before children, ending with ``patch_id``.

    Raises:
        PatchError: When the ancestry has a cycle or mixes base revisions.

    Examples:
        >>> p = Patch(base="m@r").sealed()
        >>> len(ancestors(p.id, {p.id: p}.__getitem__))
        1
    """
    order: list[Patch] = []
    seen: set[str] = set()

    def visit(pid: str, path: tuple[str, ...]) -> None:
        """Depth-first walk from ``pid``, checking for cycles along ``path``.

        Args:
            pid: Content hash of the patch currently visited.
            path: Ancestor ids on the active recursion stack for cycle detection.
        """
        if pid in path:
            raise PatchError(f"patch {pid[:12]} is its own ancestor")
        if pid in seen:
            return
        patch = lookup(pid)
        for parent in patch.parents:
            visit(parent, (*path, pid))
        seen.add(pid)
        order.append(patch)

    visit(patch_id, ())
    # Replay installs every ancestor onto one model revision, so mixed bases cannot compose.
    bases = {p.base for p in order}
    if len(bases) != 1:
        raise PatchError(f"a patch chain mixes bases: {sorted(bases)}")
    return order


def _merged(old: dict, new: dict) -> dict:
    """``old`` with ``new``'s values, merging nested dicts.

    Args:
        old: Base parameter dictionary.
        new: Override values to merge recursively onto ``old``.
    """
    out = dict(old)
    for key, value in new.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merged(out[key], value) if both else value
    return out


def qualified(patch_id: str, op: Op) -> Op:
    """``op`` with its gate and its composite gates written as full refs.

    Args:
        patch_id: Content hash of the patch that owns ``op``.
        op: Operation whose bare gate names are qualified with ``patch_id``.

    Returns:
        The operation, with no name that needs its own patch to be read.

    Examples:
        >>> op = Op(op_id="s", type="scale", params={"factor": 0.5}, gate="g")
        >>> qualified("abc", op).gate
        'abc:g'
    """

    def full(name: str) -> str:
        """Qualify a bare local gate name with ``patch_id``.

        Args:
            name: Bare op id or already qualified ``<patch-id>:<op-id>`` ref.
        """
        return name if ":" in name else ref(patch_id, name)

    params = op.params
    function = params.get("function")
    if op.type == "gate" and isinstance(function, dict) and "gates" in function:
        params = {**params, "function": {**function, "gates": [full(g) for g in function["gates"]]}}
    return op.model_copy(update={"gate": full(op.gate) if op.gate else None, "params": params})


def replay(patch_id: str, lookup: Lookup) -> list[tuple[str, Op]]:
    """The ops that applying ``patch_id`` installs, in order, each with its full ref.

    Args:
        patch_id: Content hash of the patch tip to replay from the base model.
        lookup: Callback that loads a patch record by id.

    Returns:
        Ordered ``(full_ref, op)`` pairs after applying history edits.

    Examples:
        >>> op = Op(op_id="s", type="steer", targets=["blocks.0.mlp.hook_out"],
        ...         params={"vector": [1.0]})
        >>> p = Patch(base="m@r", ops=[op]).sealed()
        >>> [r for r, _ in replay(p.id, {p.id: p}.__getitem__)] == [f"{p.id}:s"]
        True
    """
    ops: list[tuple[str, Op]] = []
    for patch in ancestors(patch_id, lookup):
        if patch.message.get("resolution") in RESCALING:
            held = [{p.id for p in ancestors(q, lookup)} for q in patch.parents]
            ops = rescaled(ops, held, parent_weights(patch.message, len(held)))
        for raw in patch.ops:
            op = qualified(patch.id, raw)
            _check_targets(op, ops)
            if op.type == "set":
                ops = [(r, _retuned(o, op) if r in op.targets else o) for r, o in ops]
            elif op.type == "drop":
                ops = [(r, o) for r, o in ops if r not in op.targets]
            elif op.type == "order":
                ops = _reordered(ops, op.targets)
            else:
                ops.append((ref(patch.id, op.op_id), op))
    return ops


def _retuned(old: Op, setter: Op) -> Op:
    """Return a copy of ``old`` with ``setter``'s parameter overrides merged in.

    Args:
        old: Existing operation in the replayed history.
        setter: ``set`` operation carrying parameter updates in ``params["params"]``.
    """
    return old.model_copy(update={"params": _merged(old.params, setter.params["params"])})


def _reordered(ops: list[tuple[str, Op]], order: Sequence[str]) -> list[tuple[str, Op]]:
    """``ops`` with the named refs moved, among their own places, into ``order``.

    Args:
        ops: Current replayed ``(ref, op)`` list.
        order: Desired relative sequence of existing op refs.
    """
    places = [i for i, (r, _) in enumerate(ops) if r in order]
    if len(places) != len(order):
        raise PatchError("an order op names refs that the history doesn't hold")
    by_ref = dict(ops)
    out = list(ops)
    for place, name in zip(places, order, strict=True):  # pragma: no mutate, equivalent: same len
        out[place] = (name, by_ref[name])
    return out


def _check_targets(op: Op, ops: list[tuple[str, Op]]) -> None:
    """A ``set`` or ``drop`` op must name ops that the history holds when it applies.

    Args:
        op: Operation about to apply during replay.
        ops: Live ``(ref, op)`` entries already in the replayed history.
    """
    if op.type in ("set", "drop"):
        live = {r for r, _ in ops}
        missing = [t for t in op.targets if t not in live]
        if missing:
            raise PatchError(f"{op.type} op {op.op_id!r} names unknown ops {missing}")


def log(patch_id: str, lookup: Lookup) -> list[Patch]:
    """The patch's history, newest first.

    Args:
        patch_id: Content hash of the tip patch.
        lookup: Callback that loads a patch record by id.

    Returns:
        Ancestor patches starting with ``patch_id`` and ending with the oldest root.

    Examples:
        >>> p = Patch(base="m@r").sealed()
        >>> c = Patch(base="m@r", parents=[p.id]).sealed()
        >>> [x.id for x in log(c.id, {p.id: p, c.id: c}.__getitem__)] == [c.id, p.id]
        True
    """
    return list(reversed(ancestors(patch_id, lookup)))


def diff(a: str, b: str, lookup: Lookup) -> dict[str, list[str]]:
    """The ops that only ``a`` applies, only ``b`` applies, and both with other params.

    Args:
        a: Content hash of the left patch tip to compare.
        b: Content hash of the right patch tip to compare.
        lookup: Callback that loads a patch record by id.

    Returns:
        Dict with sorted ref lists under ``only_a``, ``only_b``, and ``changed``.

    Examples:
        >>> a = Patch(base="m@r").sealed()
        >>> diff(a.id, a.id, {a.id: a}.__getitem__)
        {'only_a': [], 'only_b': [], 'changed': []}
    """
    left, right = dict(replay(a, lookup)), dict(replay(b, lookup))
    changed = [r for r in left.keys() & right.keys() if left[r].params != right[r].params]
    return {"only_a": sorted(left.keys() - right.keys()),
            "only_b": sorted(right.keys() - left.keys()), "changed": sorted(changed)}  # fmt: skip


@dataclass(frozen=True)
class Conflict:
    """One reason two branches can't be merged as they are."""

    kind: str  # "parameter", "order" or "footprint"
    where: str
    refs: tuple[str, ...]


def _since(tip: str, common: set[str], lookup: Lookup) -> list[tuple[str, Op]]:
    """The ops that a branch applies beyond the patches both sides share.

    Args:
        tip: Content hash of the branch tip to replay.
        common: Patch ids shared by both branches being compared.
        lookup: Callback that loads a patch record by id.
    """
    shared = {r for pid in common for r, _ in replay(pid, lookup)}
    return [(r, op) for r, op in replay(tip, lookup) if r not in shared]


def _rows(op: Op) -> set[int] | None:
    """The rows or columns a sparse edit touches, or None for the whole parameter.

    Args:
        op: Weight operation to inspect for sparse index entries.
    """
    if op.type != "sparse_add":
        return None
    return {int(i) for i in op.params["index"]}


def _overlap(a: Op, b: Op) -> bool:
    """Return whether two weight ops touch any overlapping parameter entries.

    Args:
        a: Weight operation from the left branch.
        b: Weight operation from the right branch.
    """
    ra, rb = _rows(a), _rows(b)
    same_axis = a.params.get("axis") == b.params.get("axis")
    return ra is None or rb is None or not same_axis or bool(ra & rb)


def conflicts(left: str, right: str, lookup: Lookup) -> list[Conflict]:
    """Parameter, order and footprint conflicts between two branch tips.

    Args:
        left: Content hash of the first branch tip.
        right: Content hash of the second branch tip.
        lookup: Callback that loads a patch record by id.

    Returns:
        Detected :class:`Conflict` records between ops introduced on each side.

    Examples:
        >>> a = Patch(base="m@r").sealed()
        >>> conflicts(a.id, a.id, {a.id: a}.__getitem__)
        []
    """
    common = {p.id for p in ancestors(left, lookup)} & {p.id for p in ancestors(right, lookup)}
    a, b = _since(left, common, lookup), _since(right, common, lookup)
    found = []
    for ra, oa in a:
        for rb, ob in b:
            shared = set(oa.targets) & set(ob.targets)
            if not shared or oa.type == "gate" or ob.type == "gate":
                continue
            where = sorted(shared)[0]
            weight = OP_TYPES[oa.type].family == "weight" and OP_TYPES[ob.type].family == "weight"
            if weight and _overlap(oa, ob):
                found.append(Conflict("parameter", where, (ra, rb)))
            elif not (OP_TYPES[oa.type].additive and OP_TYPES[ob.type].additive):
                found.append(Conflict("order", where, (ra, rb)))
    found += _footprints(left, right, common, lookup)
    return found


def _footprints(left: str, right: str, common: set[str], lookup: Lookup) -> list[Conflict]:
    """Units in both sides' footprints: they need the merged interference check.

    Args:
        left: Content hash of the first branch tip.
        right: Content hash of the second branch tip.
        common: Shared ancestor patch ids excluded from each side's footprint.
        lookup: Callback that loads a patch record by id.
    """

    def units(tip: str) -> dict[str, str]:
        """Map each footprint unit outside ``common`` to the patch that touched it.

        Args:
            tip: Content hash of the branch tip to scan.
        """
        return {u: p.id for p in ancestors(tip, lookup) if p.id not in common
                for u in p.evidence.get("footprint", [])}  # fmt: skip

    ua, ub = units(left), units(right)
    return [Conflict("footprint", u, (ua[u], ub[u])) for u in sorted(ua.keys() & ub.keys())]


def merge(parents: Sequence[str], ops: Sequence[Op], message: dict[str, Any], lookup: Lookup,
          provenance: dict[str, Any] | None = None) -> Patch:  # fmt: skip
    """A merge patch of ``parents``. Refuse it while a conflict is unresolved.

    ``message["resolution"]`` resolves parameter conflicts (:data:`RESOLUTIONS`). A
    ``weighted`` merge also needs ``message["weights"]``, one factor for each parent. A
    ``ties`` merge needs the ops of :func:`~.ties.ties_ops`, which drop the ops in conflict. An
    ``order`` op in ``ops`` resolves the order conflicts whose refs it names. A footprint
    conflict doesn't block the merge, but the message records it for the merge's own checks.

    Args:
        parents: Two or more parent patch ids sharing one base model.
        ops: Merge operations, such as ``order`` ops resolving order conflicts.
        message: Merge metadata dict, including ``resolution`` when needed.
        lookup: Callback that loads a patch record by id.
        provenance: Optional provenance metadata dict recorded on the merge patch.

    Returns:
        Sealed merge :class:`Patch` combining ``parents``.

    Raises:
        PatchError: When fewer than two parents, mixed bases, or unresolved conflicts exist.

    Examples:
        >>> a = Patch(base="m@r", message={"n": 1}).sealed()
        >>> b = Patch(base="m@r", message={"n": 2}).sealed()
        >>> len(merge([a.id, b.id], [], {}, {a.id: a, b.id: b}.__getitem__).parents)
        2
    """
    if len(parents) < 2:
        raise PatchError("a merge has two or more parents")
    bases = {lookup(p).base for p in parents}
    if len(bases) != 1:
        raise PatchError(f"a merge's parents must share one base, not {sorted(bases)}")
    (base,) = bases
    found = [c for i, a in enumerate(parents) for b in parents[i + 1 :]
             for c in conflicts(a, b, lookup)]  # fmt: skip
    ordered = {t for op in ops if op.type == "order" for t in op.targets}
    blocking = [c for c in found if c.kind == "order" and not set(c.refs) <= ordered]
    resolution = message.get("resolution")
    dropped = {t for op in ops if op.type == "drop" for t in op.targets}
    blocking += [
        c
        for c in found
        if c.kind == "parameter"
        and (resolution not in RESOLUTIONS or resolution == "ties" and not set(c.refs) <= dropped)
    ]
    if blocking:
        raise PatchError(f"unresolved merge conflicts: {blocking}")
    notes = [{"where": c.where, "refs": list(c.refs)} for c in found if c.kind == "footprint"]
    message = {**message, "footprint_conflicts": notes} if notes else dict(message)
    patch = Patch(base=base, parents=list(parents), ops=list(ops), message=message,
                  provenance=provenance or {}).sealed()  # fmt: skip
    replay(patch.id, lambda i: patch if i == patch.id else lookup(i))  # refuse a bad weight now
    return patch


def revert(patch_id: str, refs: Sequence[str], message: dict[str, Any], lookup: Lookup,
           provenance: dict[str, Any] | None = None) -> Patch:  # fmt: skip
    """A patch on ``patch_id`` that drops the ops ``refs`` from the replayed history.

    Args:
        patch_id: Content hash of the parent patch to revert on top of.
        refs: Full op refs to remove from the replayed history.
        message: Metadata dict describing why the ops are reverted.
        lookup: Callback that loads a patch record by id.
        provenance: Optional provenance metadata dict recorded on the revert patch.

    Returns:
        Sealed child :class:`Patch` whose single ``drop`` op removes ``refs``.

    Raises:
        PatchError: When any ref in ``refs`` is absent from the replayed history.

    Examples:
        >>> op = Op(op_id="s", type="steer", targets=["blocks.0.mlp.hook_out"],
        ...         params={"vector": [1.0]})
        >>> p = Patch(base="m@r", ops=[op]).sealed()
        >>> revert(p.id, [f"{p.id}:s"], {}, {p.id: p}.__getitem__).ops[0].type
        'drop'
    """
    live = {r for r, _ in replay(patch_id, lookup)}
    missing = [r for r in refs if r not in live]
    if missing:
        raise PatchError(f"nothing to revert at {missing}")
    op = Op(op_id="revert", type="drop", targets=list(refs))
    patch = Patch(base=lookup(patch_id).base, parents=[patch_id], ops=[op], message=message,
                  provenance=provenance or {})  # fmt: skip
    return patch.sealed()


def rebase(chain: Sequence[str], onto: str | None, base: str, lookup: Lookup) -> list[Patch]:
    """Copies of ``chain`` (oldest first, each the child of the one before) on a new parent.

    ``onto`` is the new parent, or None for the base itself. ``base`` is the new base
    revision. Each copy links its original (``rebased_from``), drops its evidence, which
    must be run again, and has its refs to earlier copies rewritten.

    Args:
        chain: Patch ids to replay in order, oldest first.
        onto: New parent patch id, or None to start directly from ``base``.
        base: New base model specifier formatted as ``<model>@<revision>``.
        lookup: Callback that loads a patch record by id.

    Returns:
        Sealed rebased :class:`Patch` copies in oldest-first order.

    Examples:
        >>> p = Patch(base="m@r1").sealed()
        >>> rebase([p.id], None, "m@r2", {p.id: p}.__getitem__)[0].base
        'm@r2'
    """
    renamed: dict[str, str] = {}
    out: list[Patch] = []
    parent = onto
    for pid in chain:
        old = lookup(pid)
        ops = [_renamed(op, renamed) for op in old.ops]
        new = Patch(base=base, parents=[parent] if parent else [], ops=ops, message=old.message,
                    provenance=old.provenance, rebased_from=old.id).sealed()  # fmt: skip
        renamed[old.id] = new.id
        out.append(new)
        parent = new.id
    return out


def _renamed(op: Op, renamed: dict[str, str]) -> Op:
    """Rewrite gate and target refs on ``op`` using the rebased patch id map.

    Args:
        op: Original operation whose refs may point to earlier patches in the chain.
        renamed: Mapping from original patch ids to their new rebased ids.
    """

    def fix(name: str) -> str:
        """Replace the patch id prefix of ``name`` if it was rebased.

        Args:
            name: Target or gate ref string to rewrite when its patch id changed.
        """
        pid, _, rest = name.partition(":")  # pragma: no mutate, equivalent: one colon in a ref
        return f"{renamed[pid]}:{rest}" if rest and pid in renamed else name

    gate = fix(op.gate) if op.gate else None
    targets = [fix(t) for t in op.targets]
    return op.model_copy(update={"gate": gate, "targets": targets})

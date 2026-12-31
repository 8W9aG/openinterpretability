"""The drawing of a patch on the layers of its base model (#15079).

The model reads from top to bottom. Each layer has an attention box and an MLP box. A kind
of change never rests on colour:

- an added part is a row of its own at its hook point, with a thick bar at its left and "+";
- an edited part is a box with a thick outline and "±", and its changed units are marked;
- a removed part has a dashed outline and "×";
- a gate is a diamond, with a line to each operation that it controls;
- an operation that this version can't draw has a dotted outline and "?".

:func:`drawing` only computes places and words. ``templates/fixes/_patch_macros.html`` draws them.
The figure is at most :data:`WIDTH` px wide, so a phone shows all of it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from openinterpretability.builder.pages.patch_changes import (
    ADDED,
    EDITED,
    GATE,
    HERE,
    REMOVED,
    UNKNOWN,
    Change,
)

WIDTH = 358  # px: the charts' width on a phone (templates/_macros.html, chart)
LEFT, RIGHT = 32, 314  # the rows' edges. The gates' lines use the space at the right.
SPACE = 6  # between the two boxes of a layer
BOX = (RIGHT - LEFT - SPACE) // 2
INSET = 8  # from a box's edge to its contents
LINE = 16  # the height of one line of text
STRIP = 12  # the height of a box's unit strip
GAP = 10  # between two rows
ARROW = 4  # px: half the width of a line's arrowhead
LANE, LANES = 8, 4  # the gates' lines: the space between them, and how many places they use
SHOWN_LAYERS = 8  # a model with more layers folds its runs of unchanged layers
RUN = 3  # the shortest run that folds
MIN_MARK = 3.0  # px: the least width of a changed neuron's mark
MIN_CELL = 4.0  # px: with less for each head, the box draws no head cells
SIGNS = {ADDED: "+", EDITED: "±", REMOVED: "×", GATE: "◇", UNKNOWN: "?"}
_TITLES = {"attn": "attention", "mlp": "MLP"}
# The places in and around a layer, from its input to its output.
_BEFORE, _INSIDE, _AFTER = 0, 1, 2


def drawing(  # long-function: one pass down the model; its two helpers share its state
    changes: Sequence[Change],
    layers: int,
    heads: int = 0,
    names: Mapping[str, str] | None = None,
) -> dict:
    """The places and the words of one diagram.

    Args:
        changes: The changes to draw.
        layers: The number of layers of the base model.
        heads: The heads of each layer, or 0 when not known.
        names: For a merge, the short name of each parent by its id.

    Returns:
        The figure's size, its ``rows`` from top to bottom, and the gates' ``links``.

    Examples:
        >>> c = Change("a:s", "steer", ADDED, "a steering vector", layer=0,
        ...            part="mlp.hook_out", where="blocks.0.mlp.hook_out")
        >>> [r["shape"] for r in drawing([c], 2)["rows"]]
        ['end', 'layer', 'bar', 'layer', 'end']
    """
    last = max([layers - 1, *(c.layer for c in changes if c.layer is not None)])
    count = last + 1
    places = _places(changes, count)
    outside = sorted((places[c.ref], i) for i, c in enumerate(changes) if c.box is None)
    y, rows, at = 0.0, [], {}

    def add(row: dict) -> None:
        """Put one row below the last one.

        Args:
            row: The row, with its ``height``.
        """
        nonlocal y
        rows.append({**row, "y": y, "middle": y + row["height"] / 2})
        y += row["height"] + GAP

    def bars(layer: int, slot: int) -> None:
        """Add the rows of the changes at one place.

        Args:
            layer: The layer, -1 for the input, or the layer count for the output.
            slot: Before or after the layer.
        """
        for (where, place, _), i in outside:
            if (where, place) == (layer, slot):
                add(_bar(changes[i], names or {}))
                at[changes[i].ref] = rows[-1]

    add({"shape": "end", "height": LINE, "text": "input tokens"})
    bars(-1, _AFTER)
    for start, stop in _runs(changes, places, count):
        if stop - start > 1:
            text = f"layers {start} to {stop - 1}: no change"
            add({"shape": "fold", "height": LINE, "text": text})
            continue
        bars(start, _BEFORE)
        inside = [c for c in changes if c.box and c.layer == start]
        add(_layer(start, inside, heads, names or {}))
        at |= {c.ref: rows[-1] for c in inside}
        bars(start, _AFTER)
    bars(count, _BEFORE)
    add({"shape": "end", "height": LINE, "text": "output"})
    return {"width": WIDTH, "height": y - GAP, "left": LEFT, "right": RIGHT, "rows": rows,
            "links": _links(changes, at), "kinds": _kinds(changes)}  # fmt: skip


def _kinds(changes: Sequence[Change]) -> list[tuple[str, str]]:
    """The kinds in the diagram with their signs, in the legend's order.

    Args:
        changes: The changes that the diagram draws.
    """
    present = {c.kind for c in changes}
    return [(kind, sign) for kind, sign in SIGNS.items() if kind in present]


def _places(changes: Sequence[Change], count: int) -> dict[str, tuple[int, int, int]]:
    """Where each change goes: its layer, its place there, and its rank among that place's rows.

    A gate goes before the first operation that it controls, so its lines run down the model.

    Args:
        changes: The changes to place.
        count: The number of layers.
    """
    by_ref = {c.ref: c for c in changes}
    places = {c.ref: _own_place(c, count) for c in changes}
    controlled = {c.ref: [o.ref for o in changes if o.gate == c.ref or c.ref in o.children]
                  for c in changes if c.kind == GATE}  # fmt: skip

    def settle(name: str, path: tuple[str, ...]) -> tuple[int, int, int]:
        """The place of one change, after the places of what it controls.

        Args:
            name: The change's reference.
            path: The gates on the way here, which end a cycle.
        """
        after = [settle(o, (*path, name)) for o in controlled.get(name, ()) if o not in path]
        if not after or by_ref[name].kind != GATE:
            return places[name]
        layer, slot, rank = min(after)
        return (layer, _BEFORE if slot == _INSIDE else slot, min(rank, 0) - 1)

    return {name: settle(name, ()) for name in by_ref}


def _own_place(change: Change, count: int) -> tuple[int, int, int]:
    """Where a change goes when no operation depends on it.

    Args:
        change: The change.
        count: The number of layers.
    """
    if change.layer is None:  # the token ids are the input, and the rest has no known place
        return (-1, _AFTER, 0) if change.part.startswith("hook_tokens") else (count, _BEFORE, 0)
    if change.box:
        return (change.layer, _INSIDE, 0)
    return (change.layer, _BEFORE if change.part == "hook_resid_pre" else _AFTER, 0)


def _runs(changes: Sequence[Change], places: Mapping[str, tuple[int, int, int]],
          count: int) -> list[tuple[int, int]]:  # fmt: skip
    """The layers as ``(first, end)`` ranges: one layer each, or a run with no change.

    Args:
        changes: The changes.
        places: The place of each change.
        count: The number of layers.
    """
    busy = {places[c.ref][0] for c in changes}
    runs, start = [], 0
    while start < count:
        end = start + 1
        if start not in busy and count > SHOWN_LAYERS:
            while end < count and end not in busy:
                end += 1
            if end - start < RUN:
                end = start + 1
        runs.append((start, end))
        start = end
    return runs


def _from(change: Change, names: Mapping[str, str]) -> str:
    """Which side of a merge a change comes from, or "" when the patch is not a merge.

    Args:
        change: The change.
        names: The short name of each parent by its id.
    """
    if not change.sources:
        return ""
    if change.sources == (HERE,):
        return "from this merge"
    return "from " + " and ".join(names.get(s, s[:12]) for s in change.sources)


def _bar(change: Change, names: Mapping[str, str]) -> dict:
    """The row of a change that is not inside a layer's box.

    Args:
        change: The change.
        names: The short name of each parent by its id.
    """
    lines = [f"{SIGNS[change.kind]} {change.what}"]
    if change.inherited:
        lines.append("already in the parent")
    if change.where:
        lines.append(change.where)
    if change.sources:
        lines.append(_from(change, names))
    return {"shape": "bar", "kind": change.kind, "height": LINE * len(lines) + INSET,
            "lines": [_fitted(line, RIGHT - LEFT - 2 * INSET) for line in lines],
            "title": " · ".join(lines)}  # fmt: skip


def _fitted(text: str, width: float) -> str:
    """``text``, cut with an ellipsis when it is wider than ``width`` px at the charts' size.

    Args:
        text: The line.
        width: The space for it.
    """
    most = _most(width)
    return text if len(text) <= most else text[: most - 1] + "…"


def _most(width: float) -> int:
    """How many characters fit in ``width`` px at the charts' text size.

    Args:
        width: The space for the line.
    """
    return int(width / 6.4)  # px: a wide guess for one 12 px character of the site's font


def _layer(index: int, inside: Sequence[Change], heads: int, names: Mapping[str, str]) -> dict:
    """The row of one layer, with its two boxes.

    Args:
        index: The layer.
        inside: The changes inside its boxes.
        heads: The heads of each layer, or 0 when not known.
        names: The short name of each parent by its id.
    """
    boxes = []
    for n, (part, title) in enumerate(_TITLES.items()):
        own = [c for c in inside if c.box == part]
        boxes.append({"part": part, "title": title, "x": LEFT + n * (BOX + SPACE), "width": BOX,
                      "kind": _box_kind(own), "lines": _box_lines(own, names),
                      "marks": _marks(own, part, heads)})  # fmt: skip
    for box in boxes:
        box["text_y"] = LINE + (STRIP + 4 if box["marks"] else 0)
    height = max(box["text_y"] + LINE * len(box["lines"]) for box in boxes) + INSET
    return {"shape": "layer", "label": f"L{index}", "height": height, "boxes": boxes}


def _box_kind(own: Sequence[Change]) -> str | None:
    """The kind that a box's outline shows: an edit before a removal, or None for no change.

    Args:
        own: The changes inside the box.
    """
    kinds = {c.kind for c in own}
    return EDITED if EDITED in kinds else REMOVED if kinds else None


def _box_lines(own: Sequence[Change], names: Mapping[str, str]) -> list[str]:
    """What a box says below its title: one phrase for each kind and source of change.

    Args:
        own: The changes inside the box.
        names: The short name of each parent by its id.
    """
    groups: dict[tuple, list[Change]] = {}
    for c in own:
        # A taken-out edit leaves its units in the model, so the box must not name them as removed.
        plain = c.kind == REMOVED and c.type != "prune"
        groups.setdefault((c.kind, plain, c.unresolved, c.unit, _from(c, names)), []).append(c)
    lines = []
    for (kind, plain, unresolved, unit, source), found in groups.items():
        if plain:
            words = "edit taken out" if len(found) == 1 else f"{len(found)} edits taken out"
        elif unresolved or unit is None:
            words = found[0].count or f"{len(found)} change{'' if len(found) == 1 else 's'}"
        else:
            indices = {u.index for c in found for u in c.units}
            total = max(c.total for c in found)
            words = f"{len(indices):,} of {total:,} {unit}s"
            if not total:
                words = f"{unit} {', '.join(map(str, sorted(indices)))}"
            elif len(words) + 2 > _most(BOX - INSET):  # the total is in the table
                words = f"{len(indices):,} {unit}s"
        lines.append(_fitted(f"{SIGNS[kind]} {words}", BOX - INSET))
        if source:
            lines.append(_fitted(source, BOX - INSET))
    return lines


def _marks(own: Sequence[Change], part: str, heads: int) -> list[dict]:
    """The unit strip of a box: a cell for each head, or a mark for each changed neuron.

    Args:
        own: The changes inside the box.
        part: ``"attn"`` or ``"mlp"``.
        heads: The heads of each layer, or 0 when not known.
    """
    units = {u.index: (c.kind, u) for c in own for u in c.units}
    if not units:
        return []
    space = BOX - 2 * INSET
    if part == "attn":
        pitch = space / heads if heads else 0
        if pitch < MIN_CELL:
            return []
        return [{"x": round(INSET + h * pitch, 1), "width": round(min(pitch - 2, STRIP), 1),
                 "kind": units[h][0] if h in units else None, "label": f"head {h}",
                 "href": units[h][1].href if h in units else None}
                for h in range(heads)]  # fmt: skip
    total = max(c.total for c in own)
    if not total:
        return []
    return [{"x": round(INSET + index / total * (space - MIN_MARK), 1), "width": MIN_MARK,
             "kind": kind, "label": f"neuron {index}", "href": unit.href}
            for index, (kind, unit) in sorted(units.items())]  # fmt: skip


def _links(changes: Sequence[Change], at: Mapping[str, dict]) -> list[dict]:
    """A line with an arrow from each gate to each row or box that it controls.

    A line to an attention box goes over the MLP box and ends at the top of the attention
    box. One line serves all of a gate's operations in the same box.

    Args:
        changes: The changes.
        at: Each change's row, by the change's reference.
    """
    pairs = [(g, c) for c in changes for g in (c.gate, *c.children) if g in at]
    gates = list(dict.fromkeys(g for g, _ in pairs))
    found: dict[tuple[str, str], list[str]] = {}
    for gate, c in pairs:
        row, lane = at[c.ref], RIGHT + LANE * (1 + gates.index(gate) % LANES)
        start = f"M{RIGHT},{at[gate]['middle']:g}H{lane}V"
        if c.box == "attn":
            x, top = LEFT + BOX // 2, row["y"]
            line = f"{start}{top - GAP / 2:g}H{x}V{top:g}"
            tip = f"M{x - ARROW},{top - ARROW:g}L{x},{top:g}L{x + ARROW},{top - ARROW:g}"
        else:
            end = row["middle"]
            line = f"{start}{end:g}H{RIGHT}"
            back = RIGHT + ARROW
            tip = f"M{back},{end - ARROW:g}L{RIGHT},{end:g}L{back},{end + ARROW:g}"
        found.setdefault((line, tip), []).append(c.op_id)
    return [{"path": line, "tip": tip, "title": "gates " + ", ".join(ops)}
            for (line, tip), ops in found.items()]  # fmt: skip

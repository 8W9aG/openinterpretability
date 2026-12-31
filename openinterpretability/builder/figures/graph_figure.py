"""The attribution graph of an explanation page: the tokens, the top units and their edges.

:mod:`openinterpretability.builder.figures.explanation_figures` draws the other figures and exports
every name here.
"""

from __future__ import annotations

from labinacan.figures.motion import reveal
from labinacan.figures.svg import WIDTH, Figure, number

from openinterpretability.builder.figures.figure_parts import (
    CYCLE,
    Drawn,
    _figure,
    _finish,
    _marker,
)


def graph(data, answer: str = "answer") -> Drawn:
    """Figure 1: the tokens, the top units by layer and the edges, built layer by layer.

    Args:
        data: Explanation figure data carrying tokens, units, and traced edges.
        answer: Target answer token text drawn on the right edge.

    Returns:
        The figure, with its static copy.

    Examples:
        >>> edge = {"source": "L1/N2+", "target": "L3/N9-", "weight": 0.5}
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5, edges=[edge])
        >>> graph(data, " cat").table
        [['from', 'to', 'weight'], ['L1/N2+', 'L3/N9-', '0.500']]
    """
    fig = _figure(
        "How the answer is built, layer by layer",
        "Top units by layer. Edge width is weight; a dashed edge pushes the answer down.",
        "Attribution graph. The prompt's tokens on the left, the top units in columns "
        "by layer, and the traced edges between them, to the answer on the right.",
    )
    layers, pos, top, height = _places(data, fig.body_top + 10)
    for i, tok in enumerate(data.tokens):
        fig.text(20, top + (i + 1) * height / (len(data.tokens) + 1), repr(tok)[1:-1], "small")
    fig.text(WIDTH - 20, top + height / 2 + 4, repr(answer)[1:-1], "head", "end")
    weights = [abs(e["weight"]) for e in data.edges] + [abs(u.attribution) for u in data.units]
    peak, layer_of = max(weights + [1e-9]), {u.label: u.layer for u in data.units}
    for k, la in enumerate(layers):
        cls = f"layer{k}"
        fig.motion += reveal(cls, 80 * k / len(layers), CYCLE)
        # Cap edges at 40 so dense graphs stay legible in the static SVG.
        for e in data.edges[:40]:
            a, b = pos.get(e["source"]), pos.get(e["target"])
            if a and b and layer_of[e["target"]] == la:
                _edge(fig, a, b, e["weight"] / peak, cls)
        for u in (u for u in data.units if u.layer == la):
            _edge(fig, pos[u.label], (WIDTH - 90, top + height / 2), u.attribution / peak, cls)
            _node(fig, pos[u.label], u, cls, above=k % 2 == 0)
        fig.text(
            pos[next(u.label for u in data.units if u.layer == la)][0],
            top + height + 14,
            f"L{la}",
            "small",
            "middle",
        )
    fig.bottom = top + height + 4
    _key(fig, fig.bottom + 26)
    fig.bottom += 32
    table = [["from", "to", "weight"]]
    table += [[e["source"], e["target"], number(e["weight"], 3)] for e in data.edges[:40]]
    return _finish("graph", fig, table, moves=True)


def _places(data, top: float):
    """The layers, each unit's (x, y) in its layer's column, and the body's top and height.

    Args:
        data: Explanation figure data containing the top units and their layers.
        top: Starting y-coordinate of the graph body, in pixels.
    """
    layers = sorted({u.layer for u in data.units})
    height = max(220, 26 * max(sum(u.layer == la for u in data.units) for la in layers))
    left, right = 120, WIDTH - 110
    pos = {}
    for i, la in enumerate(layers):
        column = [u for u in data.units if u.layer == la]
        x = left + (i + 1) * (right - left) / (len(layers) + 1)
        for j, u in enumerate(column):
            pos[u.label] = (x, top + (j + 1) * height / (len(column) + 1))
    return layers, pos, top, height


def _node(fig: Figure, at: tuple[float, float], unit, css_class: str, above: bool) -> None:
    """A unit's marker and short label. Neighbouring columns alternate, so labels don't collide.

    Args:
        fig: Target figure receiving the node group.
        at: ``(x, y)`` position of the unit marker, in pixels.
        unit: Top unit object carrying ``status`` and ``label``.
        css_class: Layer animation CSS class applied to the node group.
        above: Whether to place the text label above the marker instead of below.
    """
    x, y = at
    fig.marks.append(f'<g class="{css_class}">')
    _marker(fig, x, y, unit.status)
    fig.text(x, y - 9 if above else y + 17, unit.label.split("/")[1], "small", "middle")
    fig.marks.append("</g>")


def _key(fig: Figure, y: float) -> None:
    """The markers' key: each status's own shape, then its name.

    Args:
        fig: Target figure receiving the legend marks.
        y: Baseline y-coordinate of the legend row, in pixels.
    """
    x = 20.0
    for status, name in (
        ("VERIFIED", "VERIFIED"),
        ("NEEDS_REVISION", "NEEDS REVISION"),
        ("REJECTED", "REJECTED"),
        ("", "other"),  # pragma: no mutate, equivalent: any unmapped key draws the dot
    ):
        _marker(fig, x + 5, y - 4, status)
        fig.text(x + 14, y, name, "small")
        x += 30 + 6.2 * len(name)


def _edge(fig: Figure, a, b, weight: float, css_class: str) -> None:
    """Draw a straight attribution edge from ``a`` to ``b``.

    Args:
        fig: Target figure receiving the SVG path.
        a: Start ``(x, y)`` coordinates of the edge, in pixels.
        b: End ``(x, y)`` coordinates of the edge, in pixels.
        weight: Signed normalized weight that sets stroke width and dash style.
        css_class: Layer animation CSS class applied to the edge path.
    """
    width = 0.6 + 4 * min(1.0, abs(weight))
    style = "edge dashed" if weight < 0 else "edge"
    fig.marks.append(
        f'<path class="{style} {css_class}" stroke-width="{width:.1f}" '
        f'd="M{a[0]:.1f} {a[1]:.1f}L{b[0]:.1f} {b[1]:.1f}"/>'
    )

"""The cross-model graph of sister neurons on a model's page, and of sister heads.

There is one panel per other model that the sister search compared it with
(`open-interpretability sisters`, ``docs/analyses/sister-neurons.jsonl``). Each model is a column.
Its poles are placed by relative depth (layer over the deepest layer). So poles at the
same depth in two models of different depths sit level. Heads get their own panels, drawn
the same way (#7683). Their rows come from `open-interpretability head-sisters`
(``docs/analyses/sister-heads.jsonl``).

A line joins each VERIFIED pole to its best match, from either side's search. The higher
their correlation, the stronger the line. Sisters (mutual best matches above the rotated
basis) are drawn in colour, on top.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import median

from openinterpretability.builder.hrefs import sister_index_href, sister_match_href
from openinterpretability.builder.pages.head_sister_view import head_page_href
from openinterpretability.core.identifiers import model_slug
from openinterpretability.crossmodel.sisters import pole_href

# A pole's slug ends in /L<layer>/N<neuron>-<pole>, and a head's in /L<layer>/H<head>.
_SLUG = re.compile(r"/L(\d+)/(?:N(\d+)-(positive|negative)|H(\d+))$")
WIDTH, HEIGHT, TOP, BOTTOM = 640, 380, 34, 14
COLUMNS = (190, 450)  # this model's column, then the other's
SPREAD = 60  # the most a layer's poles spread either side of their column


@dataclass
class _Edge:
    """A pole of this model (``a``), its match in the other (``b``), and how they match."""

    a: str
    b: str
    pearson: float
    sister: bool
    rotated: float  # the reference: measured, or estimated (#8284)
    estimated: bool = False


def _layer(slug: str) -> int:
    """Return the layer index parsed from a pole or head slug.

    Args:
        slug: A pole slug or head slug that ends in ``/L<layer>/...``.
    """
    return int(_SLUG.search(slug).group(1))


def _is_head(slug: str) -> bool:
    """Whether ``slug`` names a head, not a pole.

    Args:
        slug: A pole's or a head's slug.

    >>> _is_head("m/L0/H3"), _is_head("m/L0/N3-positive")
    (True, False)
    """
    return _SLUG.search(slug).group(4) is not None


def _unit_key(slug: str) -> tuple[int, int, str]:
    """The layer, then the neuron or head, then the slug: the order of a layer's nodes.

    Args:
        slug: A pole's or a head's slug.

    >>> _unit_key("m/L2/N10-negative"), _unit_key("m/L2/H3")
    ((2, 10, 'm/L2/N10-negative'), (2, 3, 'm/L2/H3'))
    """
    layer, neuron, _, head = _SLUG.search(slug).groups()
    return int(layer), int(neuron if head is None else head), slug


def _page(slug: str) -> str:
    """The page of the pole or head that ``slug`` names.

    Args:
        slug: A pole's or a head's slug.
    """
    return head_page_href(slug) if _is_head(slug) else pole_href(slug)


def _match_href(a: str, b: str) -> str | None:
    """The page of a sister match. Only poles have one: a head's sister links to its page.

    Args:
        a: One unit's slug.
        b: The other unit's slug.
    """
    return None if _is_head(a) else sister_match_href(a, b)


def _edges(name: str, rows: dict) -> dict[str, dict[tuple[str, str], _Edge]]:
    """Return each other model's edges with ``name``.

    An edge is every row's best match, from either side, kept once per pair of poles. It
    is a sister if either side's search says so.

    Args:
        name: The model name for which to collect cross-model match edges.
        rows: Sister-search rows grouped by source unit slug.
    """
    prefix = model_slug(name) + "/"
    names = _names(rows)
    out: dict[str, dict[tuple[str, str], _Edge]] = defaultdict(dict)
    for rs in rows.values():
        for row in rs:
            if row.top is None:
                continue
            match = row.top.slug(row.other)
            if row.slug.startswith(prefix):
                other, pair = row.other, (row.slug, match)
            elif row.other == name:
                other, pair = names[_source(row)], (match, row.slug)
            else:
                continue
            # The reference is a measured rotation, or the formula's estimate (#8284).
            edge = _Edge(
                *pair, row.top.pearson, row.sister is not None, row.reference, row.estimated
            )
            old = out[other].get(pair)
            if old is None or edge.sister or (edge.pearson > old.pearson and not old.sister):
                out[other][pair] = edge
    return out


def _source(row) -> str:
    """The slug of a row's source model.

    Args:
        row: One sister-search row whose ``slug`` starts with the source model slug.
    """
    return row.slug.split("/")[0]


def _names(rows: dict) -> dict[str, str]:
    """Return model names by slug, from the models that the rows were compared with.

    For a model that was only ever searched from, it undoes :func:`model_slug`.

    Args:
        rows: Sister-search rows grouped by source unit slug.
    """
    known = {model_slug(r.other): r.other for rs in rows.values() for r in rs}
    sources = {_source(r) for rs in rows.values() for r in rs}
    return {s: known.get(s, s.replace("--", "/", 1)) for s in sources | set(known)}


def _depths(rows: dict) -> dict[str, int]:
    """Each model's layer count by name, as the rows record it.

    Args:
        rows: Sister-search rows grouped by source unit slug.
    """
    names = _names(rows)
    out: dict[str, int] = {}
    for rs in rows.values():
        for row in rs:
            for key, n in ((names[_source(row)], row.layers), (row.other, row.other_layers)):
                if n:
                    out[key] = n
    return out


def _nodes(poles: set[str], x0: float, n_layers: int, studied: set) -> dict[str, dict]:
    """Node positions: y by relative depth, each layer's poles spread about ``x0``.

    Args:
        poles: The pole or head slugs to place in one model column.
        x0: The column's horizontal center in SVG pixels.
        n_layers: The model's total layer count for relative depth scaling.
        studied: The set of unit page hrefs that exist on the site and can link out.
    """
    by_layer: dict[int, list[str]] = defaultdict(list)
    # The slug breaks ties between the two poles of a neuron. So the layout never depends on
    # the order of a set, which changes with Python's hash seed.
    for p in sorted(poles, key=_unit_key):
        by_layer[_layer(p)].append(p)
    out = {}
    for layer, ps in by_layer.items():
        step = min(5.0, 2 * SPREAD / max(len(ps) - 1, 1))
        for i, p in enumerate(ps):
            href = _page(p)
            out[p] = {
                "x": round(x0 + (i - (len(ps) - 1) / 2) * step, 1),
                "y": _y(layer, n_layers),
                "label": p.split("/", 1)[1].replace("-positive", "+").replace("-negative", "−"),
                "href": href if href in studied else None,
            }
    return out


def _y(layer: int, n_layers: int) -> float:
    """Return the SVG y coordinate for ``layer`` scaled across ``n_layers``.

    Args:
        layer: The zero-based layer index to place.
        n_layers: The model's total number of layers.
    """
    return round(TOP + (HEIGHT - TOP - BOTTOM) * layer / max(n_layers - 1, 1), 1)


def _path(a: dict, b: dict) -> str:
    """Return a horizontal cubic Bezier SVG path joining node ``a`` to node ``b``.

    Args:
        a: The left-column node dictionary with ``x`` and ``y`` coordinates.
        b: The right-column node dictionary with ``x`` and ``y`` coordinates.
    """
    mid = (a["x"] + b["x"]) / 2
    return f"M{a['x']} {a['y']} C{mid} {a['y']} {mid} {b['y']} {b['x']} {b['y']}"


def _ticks(x: float, n_layers: int, anchor: str) -> list[dict]:
    """Return layer axis tick labels positioned along one model column.

    Args:
        x: The horizontal SVG coordinate for the tick labels.
        n_layers: The model's total number of layers.
        anchor: The SVG ``text-anchor`` value, such as ``start`` or ``end``.
    """
    every = 1 if n_layers <= 12 else 2 if n_layers <= 24 else 3
    layers = sorted({*range(0, n_layers, every), n_layers - 1})
    return [{"x": x, "y": _y(i, n_layers), "label": f"L{i}", "anchor": anchor} for i in layers]


def sister_graphs(model, rows: dict, studied: set) -> list[dict]:
    """The model page's panels, one per other model, most sisters first.

    ``rows`` are pole rows (``sisters.load_rows``) or head rows (``head_sisters.by_source``),
    by source slug. Only poles have an index of sister matches, so a head panel's ``index``
    is None.

    Args:
        model: The model node whose cross-model panels to build.
        rows: Pole or head sister-search rows grouped by source unit slug.
        studied: The set of unit page hrefs built on the site.

    Returns:
        List of cross-model panel dictionaries ordered by sister count descending.

    Examples:
        >>> from types import SimpleNamespace
        >>> model = SimpleNamespace(name="gpt2", slug="gpt2", n_layers=2)
        >>> top = SimpleNamespace(pearson=0.9, slug=lambda other: "pythia/L0/N2-positive")
        >>> row = SimpleNamespace(slug="gpt2/L0/N1-positive", other="pythia", top=top,
        ...                       sister=top, reference=0.5, estimated=False,
        ...                       layers=2, other_layers=2)
        >>> panels = sister_graphs(model, {"gpt2/L0/N1-positive": [row]}, set())
        >>> [(p["other"], p["n_edges"], p["n_sisters"]) for p in panels]
        [('pythia', 1, 1)]
    """
    depths = _depths(rows)
    panels = []
    for other, edges in _edges(model.name, rows).items():
        n_a = depths.get(model.name) or model.n_layers
        n_b = depths.get(other) or 1 + max(_layer(e.b) for e in edges.values())
        panel = _panel(other, list(edges.values()), (n_a, n_b), studied)
        heads = any(_is_head(e.a) for e in edges.values())
        index = None if heads else sister_index_href(model.slug)  # its matches (#6639)
        panels.append(panel | {"index": index})
    return sorted(panels, key=lambda p: (-p["n_sisters"], p["other"]))


def _panel(other: str, edges: list[_Edge], depth: tuple[int, int], studied) -> dict:
    """One other model's panel: nodes, lines (weakest first, sisters last) and sisters.

    Args:
        other: The compared model's name.
        edges: The match edges between this model and ``other``.
        depth: The ``(this_model_layers, other_model_layers)`` layer counts.
        studied: The set of unit page hrefs built on the site.
    """
    (xa, xb), (n_a, n_b) = COLUMNS, depth
    nodes = {
        **_nodes({e.a for e in edges}, xa, n_a, studied),
        **_nodes({e.b for e in edges}, xb, n_b, studied),
    }
    edges.sort(key=lambda e: (e.sister, e.pearson))
    sisters = [e for e in edges if e.sister]
    lines = [
        {
            "d": _path(nodes[e.a], nodes[e.b]),
            "sister": e.sister,
            "opacity": round(min(max(e.pearson, 0.05), 1.0), 2),
            "label": f"{nodes[e.a]['label']} ↔ {nodes[e.b]['label']}: r {e.pearson:.2f}",
            "href": _match_href(e.a, e.b) if e.sister else None,  # its page (#6639)
        }
        for e in edges
    ]
    gaps = [abs(_layer(e.a) / max(n_a - 1, 1) - _layer(e.b) / max(n_b - 1, 1)) for e in sisters]
    return {
        "other": other,
        "width": WIDTH,
        "height": HEIGHT,
        "columns": COLUMNS,
        "nodes": list(nodes.values()),
        "lines": lines,
        "ticks": _ticks(xa - SPREAD - 14, n_a, "end") + _ticks(xb + SPREAD + 14, n_b, "start"),
        "n_edges": len(edges),
        "n_sisters": len(sisters),
        "depth_gap": round(median(gaps), 3) if gaps else None,
        "sisters": [_sister_line(e, nodes) for e in reversed(sisters)],
    }


def _sister_line(e: _Edge, nodes: dict) -> dict:
    """Return one sister-table row for edge ``e``.

    Args:
        e: The sister edge with correlation, reference baseline, and match endpoints.
        nodes: Positioned node dictionaries keyed by unit slug.
    """
    return {"a": nodes[e.a], "b": nodes[e.b], "pearson": e.pearson, "rotated": e.rotated,
            "estimated": e.estimated, "href": _match_href(e.a, e.b)}  # fmt: skip

"""The figures of an explanation page, drawn at build time from the record's data (#4479).

They use the paper figures' system (:mod:`labinacan.figures`). Each figure is
its own SVG file next to the page. An animated one also has a static copy, which shows its
last frame. The page's button swaps the two, and reduced motion stops the animation too.
No figure rests on colour alone. A status is a marker's shape, a kind of unit is a fill
pattern, and a sign is a line style. Each figure has a text alternative and a table.

1. **Graph:** the prompt's tokens, the top units by layer and the traced edges to the
   answer. It builds one layer at a time.
2. **Waterfall:** the answer's logit built up unit by unit, from the units' mean.
3. **Coverage:** the explained units' coverage against random units of the same count. With
   a ``--run``, the explained share measured before each draw, drawn point by point.
4. **Reading:** each top unit's strength at each token, with the value in each cell.
5. **Ablation:** the answer's top tokens before and after the explained units are ablated.
6. **Groups:** the superpositions, circuits and hubs that hold top units.
"""

from __future__ import annotations

from labinacan.figures.motion import reveal
from labinacan.figures.svg import WIDTH, Figure, Panel, number

from openinterpretability.builder.figures.figure_parts import (  # noqa: F401  (re-exported)
    CYCLE,
    DEFS,
    EXTRA,
    MARKERS,
    STATIC,
    Drawn,
    _figure,
    _finish,
    _marker,
)
from openinterpretability.builder.figures.graph_figure import (  # noqa: F401  (re-exported)
    _edge,
    _key,
    _node,
    _places,
    graph,
)


def figures(data, answer: str = "answer") -> list[Drawn]:
    """Every figure that ``data`` (``ExplanationFigures``) can draw, in page order.

    Args:
        data: Explanation figure data carrying tokens, units, edges, and scores.
        answer: Target answer token text displayed in the attribution graph.

    Returns:
        The figures. A figure with no data is left out.

    Examples:
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5)
        >>> [figure.name for figure in figures(data)]
        ['graph', 'waterfall']
    """
    out = [
        graph(data, answer),
        waterfall(data),
        coverage(data, None),
        reading(data),
        ablation(data),
    ]
    if data.groups:
        out.append(groups(data))
    return [d for d in out if d is not None]


def with_run(data, run, answer: str = "answer") -> list[Drawn]:
    """:func:`figures`, with the coverage figure showing the run's shares when there was one.

    Args:
        data: Explanation figure data for the prompt.
        run: Optional explanation run record providing per-draw explained shares.
        answer: Target answer token text displayed in the attribution graph.

    Returns:
        The figures, in page order.

    Examples:
        >>> from types import SimpleNamespace
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5, coverage=0.3)
        >>> drawn = with_run(data, SimpleNamespace(shares=[0.1, 0.3]))
        >>> drawn[2].table[-1]
        ['draw 2', '30.00%']
    """
    out = figures(data, answer)
    if run is not None and run.shares:
        out[2] = coverage(data, run.shares)
    return out


def waterfall(data) -> Drawn:
    """Figure 2: the logit built up from the units' mean, unit by unit in rank order.

    Args:
        data: Explanation figure data carrying ``logit``, ``net``, and ranked ``units``.

    Returns:
        The figure.

    Examples:
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5)
        >>> waterfall(data).table[1:]
        [['L1/N2+', '2.000', 'explained'], ['the rest', '0.500', 'rest']]
    """
    rest = data.net - sum(u.attribution for u in data.units)
    start = data.logit - data.net
    rows = [(u.label, u.attribution, _kind(u)) for u in data.units] + [("the rest", rest, "rest")]
    fig = _figure(
        "The answer's logit, unit by unit",
        "Solid: explained · hatched: blocked · outline: unstudied. From the units' mean.",
        "Attribution waterfall. Each bar adds one unit's attribution, in rank order, "
        "from the logit with every unit at its mean to the answer's logit.",
    )
    level, values = start, [start]
    for _, a, _ in rows:
        level += a
        values.append(level)
    low, high = min(values), max(values)
    panel = Panel(
        fig,
        (150, fig.body_top + 10, WIDTH - 190, 16 * len(rows)),
        (low, high),
        (0, 1),  # pragma: no mutate, equivalent: panel.y is unused
    )
    level = start
    for i, (label, a, kind) in enumerate(rows):
        y = panel.top + 16 * i
        cls = {"explained": "fc1", "blocked": "fhatch", "unstudied": "outline", "rest": "fneutral"}[
            kind
        ]
        x0, x1 = panel.x(level), panel.x(level + a)
        fig.bar(min(x0, x1), y + 2, abs(x1 - x0), 11, cls)
        fig.text(panel.left - 8, y + 11, f"{label} · {kind}", "small", "end")
        level += a
    panel.grid_x([low, start, high])
    panel.x_title("logit")
    table = [["unit", "attribution", "kind"]] + [[r[0], number(r[1], 3), r[2]] for r in rows]
    return _finish("waterfall", fig, table)


def _kind(u) -> str:
    """Return the waterfall fill category for unit ``u``.

    Args:
        u: Top unit object with ``explained`` and ``blocked`` flags.
    """
    return "explained" if u.explained else "blocked" if u.blocked else "unstudied"


def coverage(data, shares) -> Drawn | None:
    """Figure 3: the explained units' coverage against random units, plus run shares.

    Args:
        data: Explanation figure data with ``coverage`` and ``random_draws``.
        shares: Optional per-draw explained shares from a run, or ``None``.

    Returns:
        The figure, or ``None`` when the record measured no coverage.

    Examples:
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5, coverage=0.3, random_draws=[0.01])
        >>> coverage(data, None).table[1:]
        [['explained units', '30.00%'], ['random 1', '1.00%']]
    """
    if data.coverage is None:
        return None
    values = [data.coverage, *data.random_draws]
    # Keep zero and a positive floor in range so the axis never collapses.
    low, high = min(values + [0.0]), max(values + [0.01])
    fig = _figure(
        "What the explained units bring back, against random ones",
        "Each hollow circle is a random set of the same count; the diamond is the explained units.",
        "Coverage against random units. The share of the answer's log-probability that the "
        "explained units bring back, beside random sets of units of the same count.",
    )
    panel = Panel(fig, (60, fig.body_top + 20, WIDTH - 100, 40), (low, high), (0, 1))
    for v in data.random_draws:
        fig.marks.append(
            f'<circle class="open sneutral" cx="{panel.x(v):.1f}" cy="{panel.y(0.5):.1f}" r="5"/>'
        )
    x = panel.x(data.coverage)
    fig.motion += reveal("found", 45, CYCLE)
    fig.path(
        [
            (x, panel.y(0.5) - 8),
            (x + 8, panel.y(0.5)),
            (x, panel.y(0.5) + 8),
            (x - 8, panel.y(0.5)),
        ],
        "fc1 found",
        close=True,
    )
    fig.text(x, panel.y(0.5) - 12, f"explained {data.coverage:.1%}", "small", "middle")
    panel.grid_x([low, 0.0, high], 2)
    panel.x_title("coverage of the answer's log-probability")
    table = [["set", "coverage"], ["explained units", f"{data.coverage:.2%}"]]
    table += [[f"random {i + 1}", f"{v:.2%}"] for i, v in enumerate(data.random_draws)]
    if shares:
        _shares(fig, shares, table)
    return _finish("coverage", fig, table, moves=True)


def _shares(fig: Figure, shares: list[float], table: list[list[str]]) -> None:
    """Append a second panel showing the explained share before each draw of a run.

    Args:
        fig: Coverage figure to extend below its current bottom edge.
        shares: Explained-share values measured before each draw in the run.
        table: Accessible data table updated in place with draw rows.
    """
    top = fig.bottom + 60
    panel = Panel(
        fig, (60, top, WIDTH - 100, 120), (0, max(1, len(shares) - 1)), (0, max(shares + [0.01]))
    )
    panel.head("The explained share before each draw of the run")
    points = [(panel.x(i), panel.y(s)) for i, s in enumerate(shares)]
    for i, (x, y) in enumerate(points):
        cls = f"step{i}"
        fig.motion += reveal(cls, 90 * i / max(1, len(points) - 1), CYCLE)
        if i:
            fig.line(*points[i - 1], x, y, f"line sc1 {cls}")
        fig.dot(x, y, 3.5, f"fc1 {cls}")
    panel.grid_y([0, max(shares)], 3)
    panel.x_title("draw")
    table += [[f"draw {i + 1}", f"{s:.2%}"] for i, s in enumerate(shares)]


def reading(data) -> Drawn | None:
    """Figure 4: each top unit's strength at each token, with the value in each cell.

    Args:
        data: Explanation figure data carrying ``tokens`` and ``reading`` strengths.

    Returns:
        The figure, or ``None`` when the record holds no strengths.

    Examples:
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5, reading={"L1/N2+": [2.0]})
        >>> reading(data).table
        [['unit', 'a'], ['L1/N2+', '2.000']]
    """
    if not data.reading:
        return None
    labels, tokens = list(data.reading), data.tokens
    fig = _figure(
        "Where along the prompt each top unit is strong",
        "Darker is stronger, relative to the unit's own peak; the number is the strength.",
        "Reading along the tokens. For each top unit, its strength at each token of the "
        "prompt, as a shaded cell with the value written in it.",
    )
    left, top = 130, fig.body_top + 26
    # Cap cell width at 80 px so short prompts do not stretch cells across the figure.
    cell = min(80.0, (WIDTH - left - 30) / len(tokens))
    for j, tok in enumerate(tokens):
        fig.text(left + cell * (j + 0.5), top - 8, repr(tok)[1:-1][:10], "small", "middle")
    for i, label in enumerate(labels):
        values = data.reading[label]
        peak = max(values + [1e-9])
        y = top + 22 * i
        fig.text(left - 8, y + 15, label, "small", "end")
        for j, v in enumerate(values):
            _cell(fig, left + cell * j, y, cell, v, peak)
    fig.bottom = top + 22 * len(labels)
    table = [["unit", *[repr(t)[1:-1] for t in tokens]]]
    table += [[lab, *[number(v, 3) for v in data.reading[lab]]] for lab in labels]
    return _finish("reading", fig, table)


def _cell(fig: Figure, x: float, y: float, width: float, value: float, peak: float) -> None:
    """One shaded cell with its value in it; light text on a dark cell.

    Args:
        fig: Target figure receiving the cell rectangle and value text.
        x: Left x-coordinate of the cell, in pixels.
        y: Top y-coordinate of the cell, in pixels.
        width: Cell width, in pixels.
        value: Unit strength at this token.
        peak: Unit's peak strength across the prompt, used to normalize shading.
    """
    box = [(x, y), (x + width, y), (x + width, y + 20), (x, y + 20)]
    fig.shaded(box, "fc1 cell", 0.08 + 0.8 * value / peak)
    text = "oncell" if value / peak > 0.55 else "small"
    fig.text(x + width / 2, y + 14, number(value, 1), text, "middle")


def ablation(data) -> Drawn | None:
    """Figure 5: the answer's top tokens, before and after the explained units are ablated.

    Args:
        data: Explanation figure data carrying before-and-after token probabilities.

    Returns:
        The figure, or ``None`` when the record holds no ablation.

    Examples:
        >>> row = {"token": " cat", "before": 0.5, "after": 0.1}
        >>> from openinterpretability.core.records.explanation_records import ExplanationFigures
        >>> from openinterpretability.core.records.explanation_records import FigureUnit
        >>> unit = FigureUnit(label="L1/N2+", layer=1, kind="pole", attribution=2.0,
        ...                   status="VERIFIED", explained=True)
        >>> data = ExplanationFigures(tokens=["a"], logit=9.0, units=[unit],
        ...                           net=2.5, ablation=[row])
        >>> ablation(data).table[1:]
        [[' cat', '50.00%', '10.00%']]
    """
    if not data.ablation:
        return None
    fig = _figure(
        "The answer's top tokens, before and after ablation",
        "Solid: as the model runs · hatched: with the explained units mean-ablated.",
        "Ablation, before and after. The probability of each of the answer's top tokens, "
        "first as the model runs, then with the explained units set to their means.",
    )
    peak = max(max(r["before"], r["after"]) for r in data.ablation) or 1.0
    panel = Panel(
        fig,
        (130, fig.body_top + 10, WIDTH - 200, 30 * len(data.ablation)),
        (0, peak),
        (0, 1),  # pragma: no mutate, equivalent: panel.y is unused
    )
    for i, r in enumerate(data.ablation):
        y = panel.top + 30 * i
        fig.text(panel.left - 8, y + 16, repr(r["token"])[1:-1], "small", "end")
        for k, (key, cls) in enumerate((("before", "fc1"), ("after", "fhatch"))):
            fig.bar(panel.left, y + 2 + 12 * k, panel.x(r[key]) - panel.left, 11, cls)
            fig.text(panel.x(r[key]) + 6, y + 11 + 12 * k, f"{r[key]:.1%}", "small")
    panel.grid_x([0, peak], 2)
    panel.x_title("probability")
    table = [["token", "before", "after"]] + [
        [r["token"], f"{r['before']:.2%}", f"{r['after']:.2%}"] for r in data.ablation
    ]
    return _finish("ablation", fig, table)


def groups(data) -> Drawn:
    """Figure 6: the superpositions, circuits and hubs, each with the top units it holds.

    Args:
        data: Explanation figure data carrying group metadata and member unit labels.

    Returns:
        The figure.

    Examples:
        >>> from types import SimpleNamespace
        >>> group = {"name": "C1", "kind": "circuit", "status": "VERIFIED", "members": ["L1/N2+"]}
        >>> groups(SimpleNamespace(groups=[group])).table[1:]
        [['C1', 'circuit', 'VERIFIED', 'L1/N2+']]
    """
    fig = _figure(
        "The groups that hold the top units",
        "A superposition, circuit or hub, and its members among the top units.",
        "Groups. Each superposition, circuit and hub that holds top units, with those "
        "units listed beside it.",
    )
    y = fig.body_top + 20
    for g in data.groups:
        fig.marks.append(
            f'<rect class="outline" x="20" y="{y - 14:.1f}" width="{WIDTH - 40}" '
            f'height="22" rx="6"/>'
        )
        fig.text(30, y + 1, f"{g['kind']} {g['name']} · {g['status']}", "head")
        fig.text(330, y + 1, ", ".join(g["members"]), "small")
        y += 30
    fig.bottom = y
    table = [["group", "kind", "status", "members"]]
    table += [[g["name"], g["kind"], g["status"], ", ".join(g["members"])] for g in data.groups]
    return _finish("groups", fig, table)

"""The figure of papers/explanations-across-models/README.md, from its results.jsonl."""

from figure_motion import reveal
from figure_svg import Figure, Panel, columns

# One colour and one shape per class: closest matches, other matches, random poles.
# The shape keeps the classes apart without colour.
CLASSES = (("sister", "c1", "closest matches"), ("match", "c3", "other top matches"),
           ("random", "c2", "random poles"))  # fmt: skip
SHAPES = {"sister": "circle", "match": "square", "random": "triangle"}
SLOT_WIDTH = 0.8  # of a class's column, over which its studies spread
CYCLE = "8s"  # the classes appear one after another, each median after its dots
# When each class's dots and then its median appear, in percent of the cycle.
DOTS_AT = {"sister": 8, "match": 30, "random": 52}
MEDIAN_AFTER = 12


def _mark(fig: Figure, name: str, x: float, y: float, size: float, css_class: str) -> None:
    """One study's mark, in its class's shape (:data:`SHAPES`).

    Args:
        fig: Target figure.
        name: Class name that selects the shape from :data:`SHAPES`.
        x: Horizontal pixel position of the mark centre.
        y: Vertical pixel position of the mark centre.
        size: Radius or half-width of the mark in pixels.
        css_class: CSS class string for the mark.
    """
    shape = SHAPES[name]
    if shape == "circle":
        fig.dot(x, y, size, css_class)
    elif shape == "square":
        fig.bar(x - size * 0.9, y - size * 0.9, size * 1.8, size * 1.8, css_class)
    else:
        h = size * 1.15
        fig.path([(x, y - h), (x + h, y + h * 0.8), (x - h, y + h * 0.8)], css_class, close=True)


def _shown(fig: Figure, name: str) -> tuple[str, str]:
    """The reveal classes of a class's dots and of its median, with their keyframes.

    Args:
        fig: Target figure whose motion stylesheet gets the keyframes.
        name: Class name whose dots and median reveal rules are added.
    """
    fig.motion += reveal(f"{name}dots", DOTS_AT[name], CYCLE)
    fig.motion += reveal(f"{name}mid", DOTS_AT[name] + MEDIAN_AFTER, CYCLE)
    return f"{name}dots", f"{name}mid"


def _strip(fig: Figure, panel: Panel, studies: list[dict]) -> None:
    """Each study's balanced accuracy in its class's column, with the class median.

    Args:
        fig: Target figure.
        panel: Left panel that holds the class columns.
        studies: Study rows with non-null ``balanced_accuracy`` values.
    """
    panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
    panel.horizontal(0.5, "axis")
    for slot, (name, colour, label) in enumerate(CLASSES):
        dots, median = _shown(fig, name)
        values = sorted(s["balanced_accuracy"] for s in studies if s["class"] == name)
        for i, value in enumerate(values):
            x = slot + 0.5 + SLOT_WIDTH * ((i % 11) / 10 - 0.5)  # a fixed spread, not random
            _mark(fig, name, panel.x(x), panel.y(value), 3.5, f"f{colour} {dots}")
        mid = values[len(values) // 2] if len(values) % 2 else sum(values[len(values) // 2 - 1:
              len(values) // 2 + 1]) / 2  # fmt: skip
        fig.line(panel.x(slot + 0.15), panel.y(mid), panel.x(slot + 0.85), panel.y(mid),
                 f"line s{colour} {median}")  # fmt: skip
        fig.text(panel.x(slot + 0.5), panel.top + panel.height + 15, label, "small", "middle")


def _scatter(fig: Figure, panel: Panel, studies: list[dict]) -> None:
    """Balanced accuracy against r, for the studies of sisters and other matches.

    Args:
        fig: Target figure.
        panel: Right panel that plots accuracy against correlation ``r``.
        studies: Study rows with non-null ``balanced_accuracy`` values.
    """
    panel.grid_x([0, 0.25, 0.5, 0.75, 1], 2)
    panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2, labels=False)
    panel.horizontal(0.5, "axis")
    panel.x_title("correlation r with the source pole")
    for name, colour, _ in CLASSES[:2]:
        for s in studies:
            if s["class"] == name and s["pearson"] is not None:
                _mark(fig, name, panel.x(s["pearson"]), panel.y(s["balanced_accuracy"]), 4,
                      f"f{colour} {name}dots")  # fmt: skip


def _median(rows: list[dict], name: str) -> float:
    """The median balanced accuracy of one class over all studies, from its summary row.

    Args:
        rows: Result rows from the paper's ``results.jsonl`` file.
        name: Class name, such as ``sister``.
    """
    return next(
        r["median_balanced_accuracy"]
        for r in rows
        if r["kind"] == "class"
        and r["scope"] == "all"
        and r["class"] == name
        and r["tokenizer"] == "all"
    )


def _legend(fig: Figure, bottom: float, classes: tuple) -> None:
    """The legend in each class's shape, not only its colour, and the figure's bottom.

    Args:
        fig: Target figure.
        bottom: Pixel position of the legend's baseline, which becomes the figure's bottom.
        classes: The ``(name, colour, label)`` entries of :data:`CLASSES` to show.
    """
    x = 20.0
    for name, colour, label in classes:
        _mark(fig, name, x + 5, bottom - 4, 5, f"f{colour}")
        fig.text(x + 15, bottom, label)
        x += 26 + 6.6 * len(label)
    fig.bottom = bottom


def _gaps(fig: Figure, panel: Panel, pairs: list[tuple[dict, dict]]) -> None:
    """Each pair's gap in balanced accuracy, closest match minus random pole, largest first.

    Args:
        fig: Target figure.
        panel: Right panel, whose x range is the number of pairs.
        pairs: The (closest match, random pole) study pairs from :func:`_pairs`.
    """
    panel.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
    gaps = sorted((s["balanced_accuracy"] - r["balanced_accuracy"] for s, r in pairs),
                  reverse=True)  # fmt: skip
    step = panel.width / len(pairs)
    for i, gap in enumerate(gaps):
        fig.bar(panel.x(i) + step * 0.15, panel.y(gap), step * 0.7, panel.y(0) - panel.y(gap),
                "fneutral gaps")  # fmt: skip
    panel.horizontal(0, "axis")
    panel.x_title("pairs, largest gap first")


def transfer(rows: list[dict]) -> Figure:
    """The two panels of the figure of all studies.

    Args:
        rows: Result rows from the paper's ``results.jsonl`` file.
    """
    studies = [r for r in rows if r["kind"] == "study" and r.get("scope") is None
               and r["balanced_accuracy"] is not None]  # fmt: skip
    sister, match, random = (_median(rows, name) for name, _, _ in CLASSES)
    fig = Figure(
        [
            "A pole's explanation carries better to its closest match",
            "than to another match or a random pole",
        ],
        [
            "Each mark is a transfer study: the balanced accuracy of the source's explanation "
            "on the tested pole.",
            "Circles are closest matches, squares other matches and triangles random poles. "
            "The line marks chance.",
        ],
        f"Two plots. Left: balanced accuracy by class, with medians of {sister:.2f} for closest "
        f"matches, {match:.2f} for other matches and {random:.2f} for random poles. Right: "
        "balanced accuracy against the correlation r for closest matches and other matches.",
    )
    left, right = columns(fig, 2, 60, fig.body_top + 34, 220, (0, 3), (0, 1), gap=36)
    left.x_range = (0, 3)
    left.head("by class")
    right.x_range = (0, 1)
    right.head("against r")
    _strip(fig, left, studies)
    _scatter(fig, right, studies)
    _legend(fig, left.top + left.height + 48, CLASSES)
    return fig


def _pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """The (closest match, random pole) study pairs of the designed control, by source.

    Args:
        rows: Result rows from the paper's ``results.jsonl`` file.
    """
    pairs: dict[str, dict] = {}
    for r in rows:
        if r["kind"] == "study" and r.get("scope") == "control":
            pairs.setdefault(r["source"], {})[r["class"]] = r
    return [(p["sister"], p["random"]) for _, p in sorted(pairs.items())]


def control(rows: list[dict]) -> Figure:
    """The paired figure of the designed control: each source's two studies.

    Args:
        rows: Result rows from the paper's ``results.jsonl`` file.
    """
    pairs = _pairs(rows)
    higher = sum(s["balanced_accuracy"] > r["balanced_accuracy"] for s, r in pairs)
    fig = Figure(
        [f"In {higher} of {len(pairs)} designed pairs, the explanation carries",
         "better to the closest match than to a random pole"],
        ["Each line joins one source's closest match and its random pole, in the same model.",
         "Right: the gap in balanced accuracy for each pair, largest first."],
        f"Two plots of {len(pairs)} paired transfer studies. Left: each source's closest match "
        f"and random pole, joined by a line; the closest match is higher in {higher} pairs. "
        "Right: the difference in balanced accuracy for each pair, sorted.",
    )  # fmt: skip
    left, right = columns(fig, 2, 60, fig.body_top + 34, 220, (0, 1), (0, 1), gap=48)
    left.x_range = (-0.3, 1.3)
    left.head("each pair")
    right.x_range = (0, len(pairs))
    right.head("closest match minus random pole")
    left.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
    left.horizontal(0.5, "axis")
    fig.motion += reveal("pairlines", 40, CYCLE) + reveal("gaps", 62, CYCLE)
    sisters, randoms = _shown(fig, "sister")[0], _shown(fig, "random")[0]
    for s, r in pairs:
        fig.line(left.x(0), left.y(s["balanced_accuracy"]), left.x(1),
                 left.y(r["balanced_accuracy"]), "line sneutral soft pairlines")  # fmt: skip
        _mark(fig, "sister", left.x(0), left.y(s["balanced_accuracy"]), 3.5, f"fc1 {sisters}")
        _mark(fig, "random", left.x(1), left.y(r["balanced_accuracy"]), 3.5, f"fc2 {randoms}")
    for slot, label in ((0, "closest match"), (1, "random pole")):
        fig.text(left.x(slot), left.top + left.height + 15, label, "small", "middle")
    _gaps(fig, right, pairs)
    _legend(fig, left.top + left.height + 48, (CLASSES[0], CLASSES[2]))
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: Result rows from the paper's ``results.jsonl`` file.
    """
    return {"control.svg": control(rows), "transfer.svg": transfer(rows)}

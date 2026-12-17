"""The figures of papers/toy-superposition-finders/README.md, from its results.jsonl (#5136).

The sparse probe is a filled blue dot, the circuit finder an open orange ring, and the
best direction over the same number of neurons a small grey dot on a thin line. Each
series also has a label, so no point rests on colour alone.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel, columns

CYCLE = "8s"
FINDERS = (("sparse-probe", "sparse probe"), ("circuit", "circuit"))


def sparsities(rows: list[dict]) -> list[float]:
    """The sparsities of the summary rows, in order.

    Args:
        rows: The paper's results.

    Returns:
        The sorted sparsities.

    Examples:
        >>> sparsities([{"kind": "summary", "sparsity": 0.9}, {"kind": "summary", "sparsity": 0.0}])
        [0.0, 0.9]
    """
    return sorted({r["sparsity"] for r in rows if r["kind"] == "summary"})


def rate(rows: list[dict], finder: str, k: int, sparsity: float) -> float:
    """The share of represented features that ``finder`` recovers at ``k`` and ``sparsity``.

    Args:
        rows: The paper's results.
        finder: The finder's name.
        k: The number of neurons.
        sparsity: The sparsity.

    Returns:
        The share, from 0 to 1.

    Examples:
        >>> rate([{"kind": "summary", "finder": "circuit", "k": 2, "sparsity": 0.0,
        ...        "rate": 0.5}], "circuit", 2, 0.0)
        0.5
    """
    return next(r["rate"] for r in rows if r["kind"] == "summary" and r["finder"] == finder
                and r["k"] == k and r["sparsity"] == sparsity)  # fmt: skip


def recovery(rows: list[dict]) -> Figure:  # long-function: one figure, drawn in order
    """The share of features that each finder recovers, against sparsity, one panel per k.

    The points appear from the densest to the sparsest model, so the fall draws itself.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    xs = sparsities(rows)
    ks = sorted({r["k"] for r in rows if r["kind"] == "summary"})
    fig = Figure(
        ["Both finders recover almost every feature at sparsity 0.7, and few at 0.9 or",
         "sparser, although a direction over 16 neurons could recover every one"],
        ["Share of represented features whose found direction has a cosine of 0.9 or more with",
         "the true one, over 3 seeds. Grey: the best direction over the same number of neurons."],
        "; ".join(
            f"k = {k}: " + ", ".join(
                f"S {s}: probe {rate(rows, 'sparse-probe', k, s):.2f}, circuit "
                f"{rate(rows, 'circuit', k, s):.2f}, ceiling {rate(rows, 'ceiling', k, s):.2f}"
                for s in xs)
            for k in ks),
    )  # fmt: skip
    panels = columns(fig, len(ks), 56, fig.body_top + 40, 210, (-0.3, len(xs) - 0.7), (0, 1.05))
    for n, (k, panel) in enumerate(zip(ks, panels, strict=True)):
        panel.head(f"k = {k} neurons")
        panel.grid_y([0, 0.5, 1], 1, labels=n == 0)
        for i, s in enumerate(xs):
            fig.text(panel.x(i), panel.top + panel.height + 15, f"{s:g}", "small", "middle")
        panel.x_title("sparsity S")
        idx = range(len(xs))
        panel.curve(idx, [rate(rows, "ceiling", k, s) for s in xs], "line sneutral")
        for i, s in enumerate(xs):
            fig.dot(panel.x(i), panel.y(rate(rows, "ceiling", k, s)), 2.5, "fneutral")
        for finder, cls, mark in (("sparse-probe", "sc1", "fc1 ring"), ("circuit", "sc2", "open sc2")):
            values = [rate(rows, finder, k, s) for s in xs]
            for i in range(1, len(xs)):
                fig.line(panel.x(i - 1), panel.y(values[i - 1]), panel.x(i), panel.y(values[i]),
                         f"line {cls} k{k}s{i}")  # fmt: skip
            for i, v in enumerate(values):
                fig.dot(panel.x(i), panel.y(v), 4.5, f"{mark} k{k}s{i}")
        for i in range(len(xs)):
            fig.motion += reveal(f"k{k}s{i}", 8 + 80 * i / (len(xs) - 1), CYCLE)
    y = panels[0].top + panels[0].height + 56
    fig.dot(25, y - 4, 4.5, "fc1 ring")
    fig.text(36, y, "sparse probe (filled)", "small")
    fig.dot(185, y - 4, 4.5, "open sc2")
    fig.text(196, y, "circuit (open ring)", "small")
    fig.dot(335, y - 4, 2.5, "fneutral")
    fig.text(344, y, "best over k neurons (grey)", "small")
    fig.bottom = y
    return fig


def spread(rows: list[dict], k: int = 16) -> Figure:
    """Each feature's cosine with its found direction, against how many neurons it uses.

    Args:
        rows: The paper's results.
        k: The number of neurons that the finders keep.

    Returns:
        The figure.
    """
    width = {(r["sparsity"], r["seed"], r["feature"]): neurons_used(r["truth"])
             for r in rows if r["kind"] == "feature" and r["represented"]}  # fmt: skip
    top = max(width.values())
    fig = Figure(
        ["The more neurons a feature spreads over, the less either finder recovers it,",
         f"even with {k} neurons to choose from"],
        [f"One mark per represented feature and finder at k = {k}, all sparsities and seeds. The",
         "x axis counts the neurons that carry at least a quarter of the feature's largest weight."],
        f"Cosine of the found direction with the true one against the number of neurons the "
        f"feature uses, 1 to {top}, for the sparse probe and the circuit finder at k = {k}.",
    )  # fmt: skip
    panels = columns(fig, 2, 56, fig.body_top + 40, 230, (0, top + 1), (0, 1.05), gap=40)
    for (finder, label), panel, mark in zip(FINDERS, panels, ("fc1", "open sc2"), strict=True):
        panel.head(label)
        panel.grid_y([0, 0.5, 0.9, 1], 1, labels=finder == "sparse-probe")
        panel.grid_x([1, 5, 10, 15, 20, top] if top > 20 else [1, 5, 10, 15, top], 0)
        panel.x_title("neurons the feature uses")
        panel.horizontal(0.9, "dip")
        for r in rows:
            if r["kind"] == "finder" and r["finder"] == finder and r["k"] == k:
                x = width[(r["sparsity"], r["seed"], r["feature"])]
                fig.dot(panel.x(x), panel.y(max(r["cosine"], 0.0)), 3, mark)
    fig.text(20, panels[0].top - 24, "cosine with the true direction", "small")
    fig.bottom = panels[0].top + panels[0].height + 36
    return fig


def neurons_used(truth: list[float], share: float = 0.25) -> int:
    """The number of neurons whose weight is at least ``share`` of the largest one.

    Args:
        truth: The feature's true direction.
        share: The share of the largest weight.

    Returns:
        The number of neurons.

    Examples:
        >>> neurons_used([1.0, 0.3, 0.2, 0.0])
        2
    """
    peak = max(truth)
    return sum(v >= share * peak for v in truth)


def build(rows: list[dict]) -> dict[str, Figure]:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {"recovery.svg": recovery(rows), "spread.svg": spread(rows)}

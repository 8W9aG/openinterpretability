"""The MEMIT, growth and return figures of ``papers/rome-sequence`` (#15703).

Shapes and colours follow ``figures_rome_sequence``: a circle in the first colour is an
editor's sequence. A second editor beside it is a square in the third colour.
"""

from __future__ import annotations

from figure_svg import Figure, Panel
from figures_random_change_keep import _mark
from rome_growth_stats import EARLY, across, growth
from rome_returns import returns
from rome_sequence_stats import SPARSE, editor_of

PAIRS = ((2, "MEMIT, layers 0–2, and ROME, layer 2"), (3, "MEMIT, layers 1–3, and ROME, layer 3"))
EDITORS = (("rome", "instruct", "c1"), ("memit", "low_rank", "c3"))


def _runs(runs: list[list[dict]], editor: str, layer: int) -> list[list[dict]]:
    """The runs of one editor whose last edited layer is ``layer``.

    Args:
        runs: The rows of each results file.
        editor: ``rome``, ``memit`` or ``alphaedit``.
        layer: The last edited layer.
    """
    out = []
    for rows in runs:
        points = [r for r in rows if r["table"] == "checkpoint"]
        if editor_of(points) == editor and points[0]["edit_layer"] == layer:
            out.append(rows)
    return out


def keeps_at(rows: list[dict]) -> dict[int, int]:
    """The editor's keeps above the edited layers at each shared checkpoint.

    Args:
        rows: The rows of one run.
    """
    points = [r for r in rows if r["table"] == "checkpoint" and r["edits"] in SPARSE]
    editor = editor_of(points)
    return {r["edits"]: r["keeps_above"] for r in points if r["condition"] == editor}


def memit(runs: list[list[dict]], title: list[str]) -> Figure:
    """MEMIT's keeps beside ROME's, edit by edit, over the same explanations and facts.

    Args:
        runs: The rows of each results file.
        title: The figure's title, one item for each line.

    Returns:
        The figure. Small marks are single orders of facts, large marks their mean. The edit
        axis has one step for each checkpoint.
    """
    fig = Figure(title,
                 ["The explanations above the last edited layer that still pass, after each "
                  "count of edits.",
                  "Small marks are single orders of facts; large marks and lines are the "
                  "mean of three."],
                 "")  # fmt: skip
    top, ends = fig.body_top + 44, []
    for p, (layer, label) in enumerate(PAIRS):
        first = _runs(runs, "rome", layer)
        n0 = keeps_at(first[0])[0]
        panel = Panel(fig, (60 + p * 340, top, 290, 210), (0, len(SPARSE) - 1), (0, n0 * 1.05))
        panel.grid_y([t for t in (0, 20, 40, 60, 80) if t <= n0], 0)
        for i, n in enumerate(SPARSE):
            fig.text(panel.x(i), top + 226, str(n), "small", "middle")
        fig.text(panel.left, top - 14, label, "small")
        fig.text(panel.left + 145, top + 244, "edits", "small", "middle")
        for editor, which, colour in EDITORS:
            curves = [keeps_at(rows) for rows in _runs(runs, editor, layer)]
            shift = -0.12 if editor == "rome" else 0.12
            means = [sum(c[n] for c in curves) / len(curves) for n in SPARSE]
            xs = [i + shift for i in range(len(SPARSE))]
            panel.curve(xs, means, f"line s{colour}")
            for i, n in enumerate(SPARSE):
                for c in curves:
                    _mark(fig, which, panel.x(i + shift), panel.y(c[n]), 1.8, f"f{colour}")
                _mark(fig, which, panel.x(i + shift), panel.y(means[i]), 4.0, f"f{colour} ring")
            ends.append(
                f"{editor.upper()} to layer {layer}: {means[0]:.0f} explanations at 0 "
                f"edits, {means[SPARSE.index(13)]:.1f} at 13 and {means[-1]:.1f} at 100"
            )
    fig.alt = "; ".join(ends) + "."
    y, x = top + 274, 20.0
    for (_, which, colour), name in zip(EDITORS, ("ROME edits", "MEMIT edits"), strict=True):
        _mark(fig, which, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, name, "small")
        x += 110
    fig.bottom = y
    return fig


ARM_MARKS = (("sequence", "instruct", "c1", "ROME's cap, in sequence"),
             ("fixed", "low_rank", "c3", "cap held at its base value, in sequence"),
             ("alone", "random", "c2", "each fact alone, on the base model"))  # fmt: skip


def grow(rows: list[dict]) -> Figure:
    """Each edit's norm along the sequence, in the three arms, as a mean over the orders.

    Args:
        rows: The rows of ``growth.jsonl``.

    Returns:
        The figure.
    """
    means = {r["arm"]: r for r in across(growth(rows))}
    norms = {}
    for arm, *_ in ARM_MARKS:
        by_index: dict[int, list[float]] = {}
        for r in rows:
            if r["arm"] == arm:
                by_index.setdefault(r["index"], []).append(r["edit_norm"])
        norms[arm] = [sum(v) / len(v) for _, v in sorted(by_index.items())]
    fig = Figure(
        ["Later edits grow because ROME's cap on the edit grows with the layer's output.",
         "With the cap held at its base value, they do not"],
        ["The Frobenius norm of each ROME edit at layer 2, in the order made: the mean of "
         "three orders of facts."],
        f"From the first {EARLY} edits to the rest, the norm grows "
        + ", ".join(f"{means[a]['edit_norm']['mean']:.2f} times for {label}"
                    for a, _, _, label in ARM_MARKS) + ".",
    )  # fmt: skip
    count, high = len(norms["sequence"]), max(max(v) for v in norms.values())
    panel = Panel(fig, (80, fig.body_top + 30, 600, 220), (0, count + 1), (0, high * 1.08))
    panel.grid_y([t for t in (0, 10, 20, 30, 40) if t <= high * 1.08], 0)
    panel.grid_x([t for t in (1, 20, 40, 60, 80, 100) if t <= count], 0)
    panel.x_title("edit, in the order made")
    y, x = panel.top + panel.height + 58, 20.0
    for arm, which, colour, label in ARM_MARKS:
        for i, value in enumerate(norms[arm]):
            _mark(fig, which, panel.x(i + 1), panel.y(value), 2.6, f"f{colour}")
        _mark(fig, which, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 34 + 5.8 * len(label)
    fig.bottom = y
    return fig


SCORES = (
    ("matched_return", "random", "c2", "distance above the gate on the base model"),
    ("matched_depth", "instruct", "c1", "distance past the gate at the first failure"),
)
NAMES = {("rome", 2): "ROME, layer 2", ("rome", 3): "ROME, layer 3",
         ("alphaedit", 2): "AlphaEdit, layer 2", ("memit", 2): "MEMIT, layers 0–2",
         ("memit", 3): "MEMIT, layers 1–3"}  # fmt: skip


def back(runs: list[list[dict]]) -> Figure:
    """How well two distances to the gate tell the flips that return from those that do not.

    Args:
        runs: The rows of each results file.

    Returns:
        The figure, with one row for each group of three orders.
    """
    rows = []
    for run in runs:
        points = [r for r in run if r["table"] == "checkpoint"]
        rows.append(returns(run, editor_of(points)))
    groups = [k for k in NAMES if any((r["editor"], r["layer"]) == k for r in rows)]
    spans = {s: (min(r[s] for r in rows), max(r[s] for r in rows)) for s, *_ in SCORES}
    fig = Figure(
        ["How far an explanation falls at its first failure hints whether it will pass again.",
         "How near its gate it started does not"],
        ["The chance that a returning explanation scores above one that fails for good "
         "(AUROC), over pairs",
         "that first fail at the same checkpoint. Each mark is one sequence; "
            "0.5 is chance."],
        f"Over {len(rows)} sequences, the AUROC is {spans['matched_depth'][0]:.2f} to "
        f"{spans['matched_depth'][1]:.2f} for the distance at the first failure and "
        f"{spans['matched_return'][0]:.2f} to {spans['matched_return'][1]:.2f} for the distance "
        "on the base model.",
    )  # fmt: skip
    height = 34 * len(groups)
    panel = Panel(fig, (160, fig.body_top + 20, 520, height), (0.2, 1.0), (len(groups), 0))
    panel.grid_x([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 1)
    panel.vertical(0.5, "axis")
    for g, key in enumerate(groups):
        fig.text(panel.left - 10, panel.y(g + 0.5) + 4, NAMES[key], "small", "end")
        mine = [r for r in rows if (r["editor"], r["layer"]) == key]
        for score, which, colour, _ in SCORES:
            for j, r in enumerate(mine):
                y = panel.y(g + 0.5) + (j - (len(mine) - 1) / 2) * 8
                _mark(fig, which, panel.x(r[score]), y, 4.0, f"f{colour} ring")
    y, x = panel.top + height + 48, 20.0
    for _, which, colour, label in SCORES:
        _mark(fig, which, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 34 + 5.8 * len(label)
    fig.bottom = y
    return fig

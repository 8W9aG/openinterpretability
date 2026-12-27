"""The MEMIT, growth and return figures of ``papers/rome-sequence`` (#15703).

Shapes and colours follow ``figures_rome_sequence``: a circle in the first colour is an
editor's sequence. A second editor beside it is a square in the third colour. The other two
combinations of editor and cap are a triangle and a grey diamond.
"""

from __future__ import annotations

from figure_svg import Figure, Panel
from figures_random_change_keep import _mark
from memit_caps import cell_of
from rome_growth_stats import EARLY, across, growth
from rome_returns import returns
from rome_sequence_stats import SPARSE, editor_of

PAIRS = ((2, "last edited layer 2"), (3, "last edited layer 3"))
CELLS = (("rome", "output", "instruct", "c1", "ROME, with its own cap"),
         ("rome", "hidden", "random", "c2", "ROME, with MEMIT's cap"),
         ("memit", "output", "spectrum", "neutral", "MEMIT, with ROME's cap"),
         ("memit", "hidden", "low_rank", "c3", "MEMIT, with its own cap"))  # fmt: skip


def keeps_at(rows: list[dict]) -> dict[int, int]:
    """The editor's keeps above the edited layers at each shared checkpoint.

    Args:
        rows: The rows of one run.
    """
    points = [r for r in rows if r["table"] == "checkpoint" and r["edits"] in SPARSE]
    editor = editor_of(points)
    return {r["edits"]: r["keeps_above"] for r in points if r["condition"] == editor}


def memit(runs: list[list[dict]], title: list[str]) -> Figure:
    """ROME's and MEMIT's keeps with each cap, edit by edit, over the same explanations.

    Args:
        runs: The rows of each results file. Runs of another editor are left out.
        title: The figure's title, one item for each line.

    Returns:
        The figure. Each mark is the mean over the orders of facts. The edit axis has one
        step for each checkpoint.
    """
    cells: dict[tuple, list[dict]] = {}
    for rows in runs:
        if key := cell_of(rows):
            cells.setdefault(key[:3], []).append(keeps_at(rows))
    fig = Figure(title,
                 ["The explanations above the last edited layer that still pass, after each "
                  "count of edits:",
                  "the mean of three orders of facts. MEMIT also edits the two layers below."],
                 "")  # fmt: skip
    top, ends = fig.body_top + 44, []
    for p, (layer, label) in enumerate(PAIRS):
        n0 = cells["rome", "output", layer][0][0]
        panel = Panel(fig, (60 + p * 340, top, 290, 210), (0, len(SPARSE) - 1), (0, n0 * 1.05))
        panel.grid_y([t for t in (0, 20, 40, 60, 80) if t <= n0], 0)
        for i, n in enumerate(SPARSE):
            fig.text(panel.x(i), top + 226, str(n), "small", "middle")
        fig.text(panel.left, top - 14, label, "small")
        fig.text(panel.left + 145, top + 244, "edits", "small", "middle")
        for editor, cap, which, colour, name in CELLS:
            curves = cells.get((editor, cap, layer), [])
            if not curves:
                continue
            means = [sum(c[n] for c in curves) / len(curves) for n in SPARSE]
            panel.curve(list(range(len(SPARSE))), means, f"line s{colour}")
            for i, value in enumerate(means):
                _mark(fig, which, panel.x(i), panel.y(value), 4.0, f"f{colour} ring")
            at = dict(zip(SPARSE, means, strict=True))
            ends.append(f"{name}, to layer {layer}: {at[13]:.1f} of {n0} at 13 edits, "
                        f"{at[50]:.1f} at 50 and {at[100]:.1f} at 100")  # fmt: skip
    fig.alt = "; ".join(ends) + "."
    y = top + 274
    for i, (_, _, which, colour, name) in enumerate(CELLS):
        x, line = 20.0 + 200 * (i % 2), y + 20 * (i // 2)
        _mark(fig, which, x + 5, line - 4, 5, f"f{colour}")
        fig.text(x + 15, line, name, "small")
    fig.bottom = y + 20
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
    # A sequence with no comparable pair has no score, so it has no mark.
    scored = {s: [r[s] for r in rows if r[s] is not None] for s, *_ in SCORES}
    spans = {s: (min(v), max(v)) for s, v in scored.items()}
    fig = Figure(
        ["How far an explanation falls at its first failure hints whether it will pass again.",
         "How near its gate it started says less"],
        ["The chance that a returning explanation scores above one that fails for good "
         "(AUROC), over pairs",
         "that first fail at the same checkpoint. Each mark is one sequence; "
            "0.5 is chance."],
        f"Over {len(scored['matched_depth'])} sequences, the AUROC is "
        f"{spans['matched_depth'][0]:.2f} to {spans['matched_depth'][1]:.2f} for the distance "
        f"at the first failure and {spans['matched_return'][0]:.2f} to "
        f"{spans['matched_return'][1]:.2f} for the distance on the base model.",
    )  # fmt: skip
    height = 34 * len(groups)
    panel = Panel(fig, (160, fig.body_top + 20, 520, height), (0.2, 1.0), (len(groups), 0))
    panel.grid_x([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 1)
    panel.vertical(0.5, "axis")
    for g, key in enumerate(groups):
        fig.text(panel.left - 10, panel.y(g + 0.5) + 4, NAMES[key], "small", "end")
        mine = [r for r in rows if (r["editor"], r["layer"]) == key]
        for score, which, colour, _ in SCORES:
            for j, r in ((j, r) for j, r in enumerate(mine) if r[score] is not None):
                y = panel.y(g + 0.5) + (j - (len(mine) - 1) / 2) * 8
                _mark(fig, which, panel.x(r[score]), y, 4.0, f"f{colour} ring")
    y, x = panel.top + height + 48, 20.0
    for _, which, colour, label in SCORES:
        _mark(fig, which, x + 5, y - 4, 5, f"f{colour}")
        fig.text(x + 15, y, label, "small")
        x += 34 + 5.8 * len(label)
    fig.bottom = y
    return fig


def held_caps(runs: list[list[dict]]) -> Figure:
    """Compare moving and held caps on the same scale for both editors.

    Args:
        runs: Sequences with the original cap or a held multiple of it.
    """
    cells: dict[tuple, list[dict]] = {}
    for rows in runs:
        key = cell_of(rows)
        if key and key[2] == 2:
            point = next(r for r in rows if r["table"] == "checkpoint")
            cells.setdefault((key[0], point.get("hold_scale")), []).append(keeps_at(rows))
    fig = Figure(
        ["How many explanations survive when the cap stays fixed?"],
        ["Mean count above layer 2 over three orders. Each step is one checkpoint."],
        "",
    )
    top, ends = fig.body_top + 44, []
    arms = ((None, "instruct", "c1", "moving"), (1, "low_rank", "c3", "held"),
            (0.5, "random", "c2", "half held"))  # fmt: skip
    for p, editor in enumerate(("rome", "memit")):
        panel = Panel(fig, (60 + p * 340, top, 290, 210), (0, len(SPARSE) - 1), (0, 92))
        panel.grid_y([0, 20, 40, 60, 80], 0)
        fig.text(panel.left, top - 14, editor.upper(), "small")
        for i, n in enumerate(SPARSE):
            fig.text(panel.x(i), top + 226, str(n), "small", "middle")
        fig.text(panel.left + 145, top + 244, "edits", "small", "middle")
        for scale, which, colour, name in arms:
            curves = cells[editor, scale]
            means = [sum(c[n] for c in curves) / len(curves) for n in SPARSE]
            panel.curve(list(range(len(SPARSE))), means, f"line s{colour}")
            for i, value in enumerate(means):
                _mark(fig, which, panel.x(i), panel.y(value), 4.0, f"f{colour} ring")
            ends.append(f"{editor.upper()}, {name}: {means[-1]:.1f} after 100 edits")
    fig.alt = "; ".join(ends) + "."
    for i, (_, which, colour, name) in enumerate(arms):
        x = 62 + 172 * i
        _mark(fig, which, x, top + 270, 5, f"f{colour}")
        fig.text(x + 10, top + 274, name, "small")
    fig.bottom = top + 278
    return fig

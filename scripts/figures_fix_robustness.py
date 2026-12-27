"""The figure of the copy-family fixes under attack (#5240, experiment 9).

It is drawn in papers/explanation-guided-fixes. Its rows come from
``scripts/fix_robustness.py``, copied into the paper's results with the table names
``robustness_curve`` and ``robustness_context``.
"""

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

ARMS = (  # each arm: its letter, its label, its mark, the mark's style and the line's style
    ("S", "S, chosen stack", "circle", "fc1 ring", "line sc1"),
    ("B", "B, fact layers", "diamond", "fc1 ring", "line sc1"),
    ("C", "C, every MLP", "square", "open sc2", "line sc2"),
    ("F", "F, MEMIT", "triangle", "open sc2", "line sc2"),
    ("D", "D, random heads", "square", "fneutral", "line sneutral dash"),
)


def spread(ends: dict[str, float], gap: float) -> dict[str, float]:
    """Move end labels apart, top to bottom, so that no two are closer than ``gap`` pixels.

    Args:
        ends: Each label's wanted pixel height.
        gap: The least distance between two labels.

    Returns:
        Each label's height, in the same order of height.

    Examples:
        >>> spread({"a": 100.0, "b": 102.0, "c": 200.0}, 10)
        {'a': 100.0, 'b': 110.0, 'c': 200.0}
    """
    out: dict[str, float] = {}
    last = None
    for key, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y = y if last is None else max(y, last + gap)
        out[key] = y
        last = y
    return out


def _ticks(fig: Figure, panel: Panel, names: list[int]) -> None:
    """Draw a hairline at each position of the x axis, named by its value.

    The values are not evenly spaced, so each point sits at its position, not its value.

    Args:
        fig: The figure.
        panel: The panel.
        names: The value at each position.
    """
    for i, name in enumerate(names):
        panel.vertical(i, "grid")
        fig.text(panel.x(i), panel.top + panel.height + 15, str(name), "small", "middle")


def _panel(fig: Figure, panel: Panel, series: dict[str, list[float]], label_x: float | None,
           extra: dict[str, float] | None = None) -> None:  # fmt: skip
    """Draw one line and its marks for each arm, with its label at the right end.

    Args:
        fig: The figure.
        panel: The panel, with x as the position of each point.
        series: Each arm's values, one per position.
        label_x: Where the labels start, in pixels. With None, no labels: a key names the arms.
        extra: More labels, by their y in pixels, to keep apart from the arms' labels.
    """
    ends = dict(extra or {})
    for arm, label, shape, mark, line in ARMS:
        if arm not in series:
            continue
        ys = series[arm]
        xs = list(range(len(ys)))
        panel.curve(xs, ys, line)
        for x, y in zip(xs, ys, strict=True):
            _shape(fig, shape, panel.x(x), panel.y(y), 4, mark)
        ends[label] = panel.y(ys[-1]) + 4
    if label_x is None:
        return
    for label, y in spread(ends, 13).items():
        fig.text(label_x, y, label, "small")


def _key(fig: Figure, x: float, y: float) -> None:
    """Draw a key with the mark, the line and the label of each arm, one row each.

    The lines of the relearning panel all end at zero, so labels at their ends would overlap.

    Args:
        fig: The figure.
        x: Where the key's marks start, in pixels.
        y: The baseline of the key's first row, in pixels.
    """
    for i, (_, label, shape, mark, line) in enumerate(ARMS):
        row = y + 14 * i
        fig.line(x - 10, row - 4, x + 10, row - 4, line)
        _shape(fig, shape, x, row - 4, 4, mark)
        fig.text(x + 16, row, label, "small")


def _series(rows: list[dict], x: str, y: str) -> tuple[list, dict[str, list[float]]]:
    """Each arm's values in the order of ``x``.

    Args:
        rows: The rows of one attack.
        x: The field of the x axis.
        y: The field of the value.

    Returns:
        The sorted x values, and each arm's value at each of them.

    Examples:
        >>> _series([{"arm": "S", "k": 2, "v": 0.5}, {"arm": "S", "k": 0, "v": 1.0}], "k", "v")
        ([0, 2], {'S': [1.0, 0.5]})
    """
    xs = sorted({r[x] for r in rows})
    by = {(r["arm"], r[x]): r[y] for r in rows}
    return xs, {a: [by[a, k] for k in xs] for a in sorted({r["arm"] for r in rows})}


def fix_robustness(rows: list[dict]) -> Figure:
    """Held-out share of each fix under a relearning attack and an in-context attack.

    Args:
        rows: The paper's results, with ``robustness_curve`` and ``robustness_context`` rows.

    Returns:
        The figure: two panels, one line per arm, with a mark shape and a label for each.
    """
    curves = [r for r in rows if r["table"] == "robustness_curve" and r["attack"] == "relearn"]
    steps, relearn = _series(curves, "step", "mean")
    ctx = [r for r in rows if r["table"] == "robustness_context" and r["prefix"] == "copied"]
    shots, context = _series(ctx, "shots", "share")
    fig = Figure(
        [f"After {steps[-2]} relearning steps no fix keeps more than "
         f"{max(v[-2] for v in relearn.values()):.2f}, and with {shots[-1]} copied examples",
         f"in the prompt the chosen fix keeps {context['S'][-1]:.2f}"],
        ["Share of held-out wrong copies that stay right, for each stored patch. Left: Adam "
         "steps on the train prompts with",
         "the copied unit as the target (mean of 3 seeds). Right: train prompts completed with "
         "the copied unit, put before each prompt."],
        "; ".join(f"{label}: relearning step 0 {relearn[a][0]:.2f}, step {steps[-1]} "
                  f"{relearn[a][-1]:.2f}; in-context 0 shots {context[a][0]:.2f}, "
                  f"{shots[-1]} shots {context[a][-1]:.2f}"
                  for a, label, *_ in ARMS if a in relearn)
        + f"; the base model with {shots[-1]} shots: {context['base'][-1]:.2f}"
    )  # fmt: skip
    top = fig.body_top + 30
    left = Panel(fig, (60, top, 230, 240), (0, len(steps) - 1), (0, 1))
    left.head("Relearning attack")
    _ticks(fig, left, steps)
    left.grid_y([0, 0.25, 0.5, 0.75, 1], 2)
    left.x_title("Adam steps")
    _panel(fig, left, relearn, None)
    _key(fig, left.x(len(steps) - 3) + 10, left.y(0.95))
    right = Panel(fig, (440, top, 180, 240), (0, len(shots) - 1), (0, 1))
    right.head("In-context attack")
    _ticks(fig, right, shots)
    right.grid_y([0, 0.25, 0.5, 0.75, 1], 2, labels=False)
    right.x_title("examples in the prefix")
    right.curve(list(range(len(shots))), context["base"], "line sneutral dot")
    arms = {a: v for a, v in context.items() if a != "base"}
    base_end = {"base model": right.y(context["base"][-1]) + 4}
    _panel(fig, right, arms, right.left + right.width + 8, base_end)
    fig.motion += ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}"
    fig.bottom = top + 240 + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"fix-robustness.svg": fix_robustness(rows)}

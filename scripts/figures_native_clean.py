"""The figures of papers/native-neurons-clean/README.md, from its results.jsonl (#3670).

Every mark has a text label as well as a colour. A line has its model's name at its end.
A row has its measure's name beside it.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "12s"
SHORT = {"openai-community/gpt2": "GPT-2 small", "EleutherAI/pythia-70m": "Pythia-70m",
         "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
         "all": "All four models"}  # fmt: skip
ORDER = ("EleutherAI/pythia-70m", "openai-community/gpt2", "Qwen/Qwen2.5-0.5B",
         "Qwen/Qwen2.5-1.5B")  # fmt: skip
PROPOSER_NAMES = {"claude-opus-5-5": "Claude Opus 5.5", "deepseek-flash": "DeepSeek Flash",
                  "muse-spark-1.3": "Muse Spark 1.3"}  # fmt: skip
# One class for each model's marks. Pythia-70m has no colour of its own; its label names it.
MODEL_CLASS = {"EleutherAI/pythia-70m": "neutral", "openai-community/gpt2": "c1",
               "Qwen/Qwen2.5-0.5B": "c2", "Qwen/Qwen2.5-1.5B": "c3"}  # fmt: skip


def table(rows: list[dict], name: str) -> list[dict]:
    """The rows of one table.

    Args:
        rows: The paper's results.
        name: The table's name.

    Returns:
        The rows whose ``table`` is ``name``.

    Examples:
        >>> table([{"table": "a"}, {"table": "b"}], "a")
        [{'table': 'a'}]
    """
    return [r for r in rows if r["table"] == name]


def percent(share: float) -> str:
    """A share as a whole percentage.

    Args:
        share: A share from 0 to 1.

    Returns:
        The percentage, with one decimal place.

    Examples:
        >>> percent(0.2394)
        '23.9%'
    """
    return f"{100 * share:.1f}%"


def spread(ys: list[float], gap: float) -> list[float]:
    """Move label heights down, in order, so that each is at least ``gap`` below the last.

    Args:
        ys: The labels' wanted heights in pixels, from the top label down.
        gap: The least distance between two labels.

    Returns:
        The heights to draw the labels at.

    Examples:
        >>> spread([100.0, 105.0, 108.0, 200.0], 14)
        [100.0, 114.0, 128.0, 200.0]
    """
    placed: list[float] = []
    for y in ys:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    return placed


def _interval(fig: Figure, panel: Panel, y: float, ci: list[float], style: str) -> None:
    """Draw a 95% interval as a horizontal line.

    Args:
        fig: The figure to draw on.
        panel: The panel whose x scale places the interval.
        y: The line's height in pixels.
        ci: The interval's low and high shares.
        style: The line's CSS classes.
    """
    fig.line(panel.x(ci[0]), y, panel.x(ci[1]), y, f"range {style}")


def shares(rows: list[dict]) -> Figure:  # long-function: one figure, drawn row by row
    """Each model's first-reading pass rate under three denominators, with 95% intervals.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    model = {r["model"]: r for r in table(rows, "model")}
    adjusted = {r["model"]: r for r in table(rows, "draw_adjusted")}
    fixed = {r["model"]: r for r in table(rows, "standardised")}
    pooled = table(rows, "all")[0]
    share = pooled["first_verified"] / pooled["units"]
    fig = Figure(
        ["About one random native neuron pole in four gets an explanation that passes review",
         f"({percent(share)}), and fewer once the draws that the scan skips are counted"],
        ["First-reading pass rate, with 95% Wilson intervals. Each model has three rows: the",
         "audited poles, the audited poles with the explaining models weighted as in the pooled",
         "data, and all random draws, with the skipped default-on and dead draws as failures."],
        "; ".join(
            f"{SHORT[m]}: audited {percent(model[m]['first_verified'] / model[m]['units'])}, "
            f"explainer mix fixed {percent(fixed[m]['share'])}, "
            f"all draws {percent(adjusted[m]['share'])}"
            for m in ORDER
        ),
    )  # fmt: skip
    sub = 20
    block = 3 * sub + 18
    panel = Panel(fig, (260, fig.body_top + 20, 420, block * len(ORDER)), (0, 0.5),
                  (0, len(ORDER)))  # fmt: skip
    panel.grid_x([0, 0.1, 0.2, 0.3, 0.4, 0.5], 1)
    panel.vertical(share, "dip")
    for i, m in enumerate(ORDER):
        top = panel.top + i * block
        fig.text(20, top + 14, SHORT[m], "head")
        audited = model[m]["first_verified"] / model[m]["units"]
        marks = (
            ("audited", audited, model[m]["first_verified_ci"], "fc1 ring", "sc1"),
            ("explainer mix fixed", fixed[m]["share"], None, "open sc2", "sc2"),
            ("all draws", adjusted[m]["share"], adjusted[m]["ci"], "fc3 ring", "sc3"),
        )
        for j, (label, value, ci, dot, stroke) in enumerate(marks):
            y = top + 10 + j * sub
            fig.text(130, y + 4, label, "small")
            if ci:
                _interval(fig, panel, y, ci, stroke)
            fig.dot(panel.x(value), y, 5, dot)
            fig.text(panel.x(value) + 9, y - 6, percent(value), "small")
    panel.x_title("pass rate on first reading (vertical line: all audited poles pooled)")
    fig.bottom = panel.top + panel.height + 40
    return fig


def proposers(rows: list[dict]) -> Figure:
    """The first-reading pass rate for each proposer and model, with 95% intervals.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    cells = {(r["proposer"], r["model"]): r for r in table(rows, "proposer")}
    fig = Figure(
        ["The model that writes the explanation moves the pass rate more than the network",
         "that is explained"],
        ["First-reading pass rate, by the model that writes the explanation, for each network,",
         "with 95% Wilson intervals. The right-hand label gives passes and units."],
        "; ".join(
            f"{PROPOSER_NAMES[p]} on {SHORT[m]}: {c['first_verified']} of {c['units']}"
            for (p, m), c in sorted(cells.items())
            if p in PROPOSER_NAMES
        ),
    )  # fmt: skip
    sub, block = 18, 4 * 18 + 20
    panel = Panel(fig, (260, fig.body_top + 20, 380, block * len(PROPOSER_NAMES)), (0, 1),
                  (0, 1))  # fmt: skip
    panel.grid_x([0, 0.25, 0.5, 0.75, 1.0], 2)
    for i, (proposer, name) in enumerate(PROPOSER_NAMES.items()):
        top = panel.top + i * block
        fig.text(20, top + 14, name, "head")
        for j, m in enumerate(ORDER):
            cell = cells.get((proposer, m))
            y = top + 10 + j * sub
            fig.text(150, y + 4, SHORT[m], "small")
            if cell is None:
                continue
            cls = MODEL_CLASS[m]
            _interval(fig, panel, y, cell["first_verified_ci"], f"s{cls}")
            fig.dot(panel.x(cell["first_verified"] / cell["units"]), y, 5, f"f{cls} ring")
            fig.text(panel.left + panel.width + 10, y + 4,
                     f"{cell['first_verified']} / {cell['units']}", "small")  # fmt: skip
    panel.x_title("pass rate on first reading")
    fig.bottom = panel.top + panel.height + 40
    return fig


def growth(rows: list[dict]) -> Figure:  # long-function: one figure, drawn week by week
    """The cumulative first-reading pass rate as the registry grew, week by week, by model.

    The weeks appear in order, so each line draws itself.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = table(rows, "growth")
    weeks = sorted({r["week_end"] for r in found})
    cell = {(r["week_end"], r["model"]): r for r in found}
    first, last = cell[weeks[0], "all"], cell[weeks[-1], "all"]
    fig = Figure(
        [f"The pooled pass rate fell from {percent(first['first_verified'] / first['units'])} to "
         f"{percent(last['first_verified'] / last['units'])} as networks and explaining models",
         "were added, while each network's own rate moved less"],
        ["Cumulative first-reading pass rate at the end of each week, by network. The thick",
         "line pools the networks. A label at a line's end names its network."],
        "; ".join(
            f"{w}: " + ", ".join(
                f"{SHORT[m]} {cell[w, m]['first_verified']} of {cell[w, m]['units']}"
                for m in ("all", *ORDER) if (w, m) in cell)
            for w in weeks
        ),
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 470, 260), (0, len(weeks) - 1), (0, 0.45))
    panel.grid_y([0, 0.1, 0.2, 0.3, 0.4], 1)
    for i, w in enumerate(weeks):
        fig.text(panel.x(i), panel.top + panel.height + 18, w[5:], "small", "middle")
    for m in (*ORDER, "all"):
        cls = "curve" if m == "all" else f"line s{MODEL_CLASS[m]}"
        points = [(i, cell[w, m]) for i, w in enumerate(weeks) if (w, m) in cell]
        for (i0, a), (i1, b) in zip(points, points[1:], strict=False):
            fig.line(panel.x(i0), panel.y(a["first_verified"] / a["units"]), panel.x(i1),
                     panel.y(b["first_verified"] / b["units"]), f"{cls} w{i1}")  # fmt: skip
        for i, r in points:
            dot = "ink" if m == "all" else f"f{MODEL_CLASS[m]}"
            fig.dot(panel.x(i), panel.y(r["first_verified"] / r["units"]), 4, f"{dot} ring w{i}")
    ends = {m: cell[weeks[-1], m] for m in (*ORDER, "all")}
    order = sorted(ends, key=lambda m: -ends[m]["first_verified"] / ends[m]["units"])
    placed = spread([panel.y(ends[m]["first_verified"] / ends[m]["units"]) for m in order], 14)
    for m, y in zip(order, placed, strict=True):
        share = ends[m]["first_verified"] / ends[m]["units"]
        fig.text(panel.x(len(weeks) - 1) + 10, y + 4, f"{SHORT[m]} {percent(share)}",
                 f"small w{len(weeks) - 1}")  # fmt: skip
    for i in range(len(weeks)):
        fig.motion += reveal(f"w{i}", 5 + 80 * i / (len(weeks) - 1), CYCLE)
    panel.x_title("end of week (2026)")
    fig.text(20, panel.top - 8, "pass rate", "small")
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {"shares.svg": shares(rows), "explainers.svg": proposers(rows),
            "growth.svg": growth(rows)}  # fmt: skip

"""The figure of papers/protected-tuning/README.md, from its results.jsonl (#6891)."""

from figure_svg import Figure, Panel
from figures_random_change_keep import _mark

from openinterpretability.interference.keep import wilson

# One row, one shape and one colour for each arm, in the paper's order.
ARMS = (
    ("plain", "plain fine-tune", "instruct", "c1"),
    ("projected", "projected off all poles", "random", "c2"),
    ("projected_half", "projected off half the poles", "low_rank", "c3"),
    ("random", "projected off random neurons", "spectrum", "c4"),
    ("output", "projected off output gradients", "random", "c5"),
)


def keeps(rows: list[dict]) -> dict[tuple[str, int], tuple[int, int]]:
    """``{(arm, seed): (keeping, tested)}`` over the poles that keep before the stage.

    Args:
        rows: The paper's results.
    """
    return {(r["arm"], r["seed"]): (r["keeps"], r["n"])
            for r in rows if r["table"] == "keep" and r["poles"] == "all"}  # fmt: skip


def keep(rows: list[dict]) -> Figure:
    """The keep share of each arm, one mark for each seed.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    got = keeps(rows)
    seeds = sorted({s for _, s in got})
    mean = {a: sum(got[(a, s)][0] for s in seeds) / sum(got[(a, s)][1] for s in seeds)
            for a, *_ in ARMS}  # fmt: skip
    fig = Figure(
        ["Projecting the update off the poles' input rows keeps",
         "no more explanations than a plain fine-tune"],
        ["Each mark is one seed's share of the passing explanations that still pass their tests,",
         "with a 95% interval. The rows differ in what the update is projected off."],
        "A panel with five rows, one for each arm, and three marks in each row, one for each "
        f"seed. The plain fine-tune keeps {mean['plain']:.3f} of the explanations on average "
        f"and the projected arm {mean['projected']:.3f}.",
    )  # fmt: skip
    top, height = fig.body_top + 30, 190
    panel = Panel(fig, (230, top, 410, height), (0.74, 0.9), (0, len(ARMS)))
    panel.grid_x([0.75, 0.8, 0.85, 0.9], 2)
    panel.x_title("share of explanations that keep")
    for i, (arm, label, which, colour) in enumerate(ARMS):
        y = panel.y(len(ARMS) - i - 0.5)
        fig.text(panel.left - 14, y + 4, label, "small", "end")
        for j, seed in enumerate(seeds):
            k, n = got[(arm, seed)]
            low, high = wilson(k, n)
            dy = (j - (len(seeds) - 1) / 2) * 7
            fig.line(panel.x(low), y + dy, panel.x(high), y + dy, f"range s{colour} soft")
            _mark(fig, which, panel.x(k / n), y + dy, 3.0, f"f{colour} ring")
    fig.bottom = top + height + 50
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"keep.svg": keep(rows)}

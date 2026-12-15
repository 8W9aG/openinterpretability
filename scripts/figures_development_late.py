"""Figure 4 of papers/neuron-development: the checkpoints from step 64,000 on (#4156).

The main run reads one checkpoint between steps 64,000 and 143,000. The late run reads one
every 8,000 steps (``results.late.jsonl``). The figure shows how far the poles move over each
interval, and how many explanations fail at each checkpoint.
"""

from figure_svg import Figure, Panel
from figures_development import _bands, _positive
from figures_development_savings import shortfall

MAIN_GRID = (64_000, 128_000, 143_000)  # the main run's checkpoints in the late range


def breaks(rows: list[dict]) -> list[dict]:
    """The poles that hold at each step of :data:`MAIN_GRID` and fail at a step between.

    Args:
        rows: The late run's results.

    Returns:
        One dict per pole: ``slug``, and ``fails``, each ``(step, shortfall)`` at which the
        pole fails. In slug order.
    """
    by_pole: dict[str, list[dict]] = {}
    for r in rows:
        if r["table"] == "pole":
            by_pole.setdefault(r["slug"], []).append(r)
    out = []
    for slug, own in sorted(by_pole.items()):
        holds = {r["step"]: r["holds"] for r in own}
        if not all(holds.get(st) for st in MAIN_GRID):
            continue  # it fails on the main grid too, so the late grid adds no break
        fails = [(r["step"], shortfall(r["specificity"], r["sensitivity"]))
                 for r in sorted(own, key=lambda r: r["step"]) if not r["holds"]]  # fmt: skip
        if fails:
            out.append({"slug": slug, "fails": fails})
    return out


def failures(rows: list[dict]) -> list[tuple[int, int, int]]:
    """``(step, near, far)`` at each step: the explanations that fail by one test prompt, or more.

    Args:
        rows: The late run's results.

    Returns:
        One tuple per step, in step order.
    """
    poles = [r for r in rows if r["table"] == "pole"]
    out = []
    for step in sorted({r["step"] for r in poles}):
        short = [shortfall(r["specificity"], r["sensitivity"])
                 for r in poles if r["step"] == step and not r["holds"]]  # fmt: skip
        out.append((step, sum(s == 1 for s in short), sum(s > 1 for s in short)))
    return out


def _panels(fig: Figure, steps: list[int]) -> tuple[Panel, Panel]:
    """The correlation panel and the failure panel, with their grids and labels.

    Args:
        fig: Figure to add the two panels to.
        steps: The late run's checkpoints.
    """
    span = (steps[0] - 4_000, steps[-1] + 4_000)
    left = Panel(fig, (64, fig.body_top + 28, 380, 240), span, (0.6, 1.0))
    right = Panel(fig, (500, fig.body_top + 28, 236, 240), span, (0, 25))
    left.head("Correlation between poles' activations")
    right.head("Explanations that fail")
    for panel in (left, right):
        for st in steps:
            if st % 16_000 == 0 or st == steps[-1]:
                fig.line(panel.x(st), panel.top, panel.x(st), panel.top + panel.height, "grid")
                fig.text(panel.x(st), panel.top + panel.height + 15, f"{st // 1000}k", "small",
                         "middle")  # fmt: skip
        panel.x_title("training step")
    left.grid_y((0.6, 0.7, 0.8, 0.9, 1.0), places=1)
    right.grid_y((0, 5, 10, 15, 20, 25), places=0)
    return left, right


def figure(rows: list[dict]) -> Figure:
    """Figure 4: adjacent correlations 8,000 steps apart, and the failures at each checkpoint.

    Args:
        rows: The late run's results.

    Returns:
        The figure.
    """
    poles = _positive([r for r in rows if r["table"] == "pole"])
    steps = sorted({r["step"] for r in poles})
    n = len({r["slug"] for r in rows if r["table"] == "pole"})
    broken = breaks(rows)
    fig = Figure(
        ["Between the main run's late checkpoints, the poles drift",
         "smoothly, but explanations fail and come back"],
        [f"Left: {len({r['slug'] for r in poles})} positive poles of Pythia-70m, one checkpoint "
         "every 8,000 steps. Solid: the median",
         "correlation with the checkpoint before; the band holds the middle half. Dashed: the",
         f"median correlation with the final form. Right: of {n} explanations, those that fail",
         "at each checkpoint, by one test prompt (light) or by more (dark)."],
        f"A band of correlations between checkpoints 8,000 steps apart, with a median that "
        f"rises slowly from about 0.92 to 0.95, beside bars of the explanations that fail at "
        f"each checkpoint. {len(broken)} explanations that hold at steps 64,000, 128,000 and "
        f"143,000 fail at a checkpoint between them.",
    )  # fmt: skip
    fig.motion += ".dash{stroke-dasharray:6 4}"
    left, right = _panels(fig, steps)
    bands = _bands(poles, "r_prev")
    upper = [(left.x(st), left.y(hi)) for st, _, _, hi in bands]
    lower = [(left.x(st), left.y(lo)) for st, lo, _, _ in reversed(bands)]
    fig.shaded(upper + lower, "fwash", 0.9)
    left.curve([b[0] for b in bands], [b[2] for b in bands], "curve")
    final = [b for b in _bands(poles, "r_final") if b[0] < steps[-1]]
    left.curve([b[0] for b in final], [b[2] for b in final], "line sneutral dash")
    fig.text(left.x(steps[0]) + 4, left.y(0.775), "with the final form", "small")
    fig.text(left.x(steps[-1]), left.y(0.975), "with the checkpoint before", "small", "end")
    width = right.x(steps[1]) - right.x(steps[0]) - 4
    for step, near, far in failures(rows):
        x = right.x(step) - width / 2
        fig.bar(x, right.y(0), width, right.y(far) - right.y(0), "fc2")
        fig.bar(x, right.y(far), width, right.y(far + near) - right.y(far), "fc1 soft")
        if not near + far:  # the final step, where each explanation holds by selection
            fig.text(right.x(step), right.y(0) - 6, "0", "small", "middle")
    fig.bottom = left.top + left.height + 36
    return fig

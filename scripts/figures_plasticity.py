"""The plasticity figure of papers/neuron-development: fine-tuning four checkpoints (#6524)."""

import math

from figure_svg import Figure, Panel

CURVE_LR = 1e-5  # the rate whose loss curves the left panel draws
MAX_LR = (
    3e-5  # the right panel's highest rate: the next one sends the final checkpoint's fall to −40%
)
NAMES = {4_000: "4k", 16_000: "16k", 64_000: "64k", 143_000: "143k"}


def curves(rows: list[dict], lr: float) -> dict[int, list[tuple[int, float]]]:
    """The mean fall in held-out loss, in percent, at each update, for each checkpoint.

    Args:
        rows: The ``run`` rows of ``results.plasticity.jsonl``.
        lr: The learning rate to read.

    Returns:
        For each checkpoint step, ``(update, fall in percent)`` in update order. The mean is
        over the seeds, and the start is the checkpoint's own loss at update 0.
    """
    runs: dict[tuple[int, int], dict[int, float]] = {}
    for r in rows:
        if r.get("table") == "run" and r["lr"] == lr:
            runs.setdefault((r["step"], r["seed"]), {})[r["update"]] = r["loss"]
    out: dict[int, list[tuple[int, float]]] = {}
    for step in sorted({s for s, _ in runs}):
        own = [c for (s, _), c in runs.items() if s == step]
        out[step] = [
            (u, 100 * (1 - sum(c[u] for c in own) / sum(c[0] for c in own))) for u in sorted(own[0])
        ]
    return out


def _labels(panel: Panel, ends: list[tuple[float, str]]) -> None:
    """Name each line at its right end, 11 px apart so no labels overlap.

    Args:
        panel: The panel.
        ends: The ``(y pixel, name)`` of each line's end.
    """
    last = -math.inf
    for y, name in sorted(ends):
        y = max(y + 4, last + 11)
        panel.figure.text(panel.left + panel.width + 6, y, name, "small")
        last = y


def _lines(
    left: Panel,
    right: Panel,
    first: dict[int, list[tuple[int, float]]],
    final: dict[float, dict[int, list[tuple[int, float]]]],
    lrs: list[float],
) -> None:
    """Draw each checkpoint's line in both panels, and name it at its right end.

    Args:
        left: The panel of loss curves.
        right: The panel of falls by rate.
        first: The curves at :data:`CURVE_LR`.
        final: The curves at each rate.
        lrs: The rates of the right panel.
    """
    ends_left, ends_right = [], []
    for step, pts in first.items():
        left.curve([u for u, _ in pts], [v for _, v in pts], "curve")
        ends_left.append((left.y(pts[-1][1]), NAMES[step]))
        by_lr = [final[lr][step][-1][1] for lr in lrs]
        right.curve(range(len(lrs)), by_lr, "curve")
        ends_right.append((right.y(by_lr[-1]), NAMES[step]))
    left.horizontal(0, "axis")
    right.horizontal(0, "axis")
    _labels(left, ends_left)
    _labels(right, ends_right)


def figure(rows: list[dict]) -> Figure:
    """Held-out loss while four checkpoints learn new text: the late ones do not fall faster.

    Args:
        rows: The rows of ``results.plasticity.jsonl``.

    Returns:
        The figure.
    """
    lrs = sorted({r["lr"] for r in rows if r.get("table") == "run" and r["lr"] <= MAX_LR})
    first = curves(rows, CURVE_LR)
    updates = [u for u, _ in next(iter(first.values()))]
    seeds = len({r["seed"] for r in rows if r.get("table") == "run"})
    final = {lr: curves(rows, lr) for lr in lrs}
    low = math.floor(min(v for c in final.values() for pts in c.values() for _, v in pts) / 5) * 5
    fig = Figure(
        ["Late checkpoints of Pythia-70m do not learn new text faster",
         "than the step-4,000 checkpoint, and the final one forgets"],
        ["Left: the fall in held-out loss while each checkpoint trains on new text at a rate of",
         f"{CURVE_LR:g}, as the mean of {seeds} seeds. Right: the fall after {updates[-1]} updates",
         "at each rate. One line for each checkpoint, named at its right end. A fall below zero",
         "is a rise in loss."],
        "Two panels of four lines, one for each checkpoint at steps 4,000, 16,000, 64,000 and "
        "143,000. The first three fall by about half a percent at the best rate. The last "
        "rises at every rate above 1e-6, by 6.6% at a rate of 1e-5.",
    )  # fmt: skip
    left = Panel(fig, (64, fig.body_top + 28, 270, 240), (0, updates[-1]), (low, 1.0))
    right = Panel(fig, (430, fig.body_top + 28, 270, 240), (0, len(lrs) - 1), (low, 1.0))
    ticks = tuple(range(low, 1, 5))
    for panel, head in ((left, "Fall at a rate of " + f"{CURVE_LR:g} (%)"),
                        (right, f"Fall after {updates[-1]} updates (%)")):  # fmt: skip
        panel.head(head)
        panel.grid_y(ticks, places=0)
    left.grid_x([0, 40, 80, 120][: 1 + updates[-1] // 40], places=0)
    left.x_title("updates")
    for i, lr in enumerate(lrs):
        right.figure.line(right.x(i), right.top, right.x(i), right.top + right.height, "grid")
        right.figure.text(right.x(i), right.top + right.height + 15, f"{lr:g}", "small", "middle")
    right.x_title("learning rate")
    _lines(left, right, first, final, lrs)
    fig.bottom = left.top + left.height + 36
    return fig

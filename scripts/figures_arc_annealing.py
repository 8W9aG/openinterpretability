"""Show all guarded width proposals in the first fit of the ARC study."""

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure


def trajectory(rows):
    """Select proposals in time order, including the restart and final rollback.

    Args:
        rows: All scores and development decisions.
    """
    arms = {r["arm"]: r for r in rows if r["seed"] == 16262}
    steps = sorted(k for k in arms if k.startswith("step-"))
    return [arms[k] for k in ("teacher", *steps, "prune", "pair-0", "pair-1", "final")]


def panel(fig, y, title, values, limit, points):
    """Use zero-based bars and print each measured count.

    Args:
        fig: Shared drawing.
        y: Baseline.
        title: Axis title.
        values: Counts.
        limit: Axis maximum.
        points: X coordinates.
    """
    fig.text(20, y - 90, title, "head")
    fig.line(22, y, 736, y, "axis")
    for j, (x, v) in enumerate(zip(points, values, strict=True)):
        h = 64 * v / limit
        fig.bar(x - 7, y - h, 14, h, "fc1" if j < 20 else "fc3")
        fig.text(x, y - h - 5, str(v), "ink", "middle")


def build(rows):  # long-function: Draw all panels against the same timeline.
    """Draw the first run. The marker moves through measured attempts only.

    Args:
        rows: Gate rows by arm and seed.
    """
    runs = trajectory(rows)
    fig = Figure(
        ["Pruning before merging kept 100 answers with 35 neurons"],
        [
            "Seed 16262  /  Each column is a trial. A cross marks a rollback on development data.",
            "The bottom panel shows losses on held-out questions. They never selected a step.",
        ],
        "The first merge path stopped at 53 neurons. After pruning, 35 neurons lost one "
        "nearby answer. A trial at 25 lost four. Both got all 100 fitted questions right.",
    )
    x = [35 + i * 30 for i in range(len(runs))]
    top = fig.body_top + 47
    # Keep the restart distinct even without colour or motion.
    split = (x[19] + x[20]) / 2
    fig.line(split, top - 15, split, top + 363, "axis")
    fig.text(20, top - 13, "Merge from all questions", "head")
    fig.text(730, top - 13, "Prune first", "head", "end")
    panel(fig, top + 110, "Added neurons", [r["units"] for r in runs], 124, x)
    panel(
        fig,
        top + 221,
        "Fitted answers right out of 100",
        [r["scores"]["target"]["right"] for r in runs],
        100,
        x,
    )
    panel(
        fig,
        top + 332,
        "Answers lost among 524 nearby successes",
        [r["scores"]["gate"]["lost"] for r in runs],
        24,
        x,
    )
    for at, r in zip(x, runs, strict=True):
        label = "×" if not r.get("keep", True) else "●"
        fig.text(at, top + 349, label, "ink", "middle")
    stops = even_stops([translate(at, top + 362) for at in x], 80)
    fig.motion += animate(
        "now", stops, "10s", timing="step-end", hold=stops[-1][1], rest=stops[-1][1]
    )
    fig.dot(0, 0, 5, "ink ring now")
    for j, (cls, css) in enumerate(counter("trial", [float(s[:-1]) for s, _ in stops], "10s")):
        fig.motion += css
        fig.text(730, top + 389, f"{j + 1} / {len(x)}", "small " + cls, "end")
    fig.text(
        20,
        top + 389,
        "●  Kept     ×  Rejected     |     Last column: restored 35-neuron fit",
        "small",
    )
    fig.bottom = top + 360
    return {"trajectory.svg": fig}


def full(rows):
    """Trace compression and ordinary text damage on the first full fit.

    Args:
        rows: Full test records including controls.
    """
    arms = {r["arm"]: r for r in rows if r.get("seed", 162630) == 162630}
    # Show the first assignment before repair alongside the two frozen fits.
    stages = ["separate", "pruned", "relu", "selected", "guard-relu"]
    runs = [arms[k] for k in stages]
    fig = Figure(
        ["Compression raised ordinary text KL above the limit"],
        [
            "Seed 162630  /  All 2,376 questions were fitted. A lower KL means less change.",
            "The last column changes the input weights with more ordinary training text.",
        ],
        "Pruning kept all answers. At 708 neurons the first complete fit exceeded the "
        "ordinary text limit of one thousandth of a nat.",
    )
    x = [88, 232, 376, 520, 664]
    y = fig.body_top + 114
    panel(fig, y, "Added neurons", [r["units"] for r in runs], 1900, x)
    panel(
        fig,
        y + 120,
        "Fitted answers lost relative to a perfect score",
        [2376 - r["scores"]["target"]["right"] for r in runs],
        3,
        x,
    )
    values = [round(1000 * r["text"]["kl"], 3) for r in runs]
    limit = max(8, max(values))
    panel(fig, y + 240, "Ordinary text KL in thousandths of a nat", values, limit, x)
    line = y + 240 - 64 / limit
    fig.line(22, line, 736, line, "axis")
    for at, label in zip(
        x, ["Separate", "Pruned", "Grouped", "Repaired", "More text"], strict=True
    ):
        fig.text(at, y + 262, label, "ink", "middle")
    fig.text(20, y + 290, "Upper horizontal line in the last panel = limit of 1", "small")
    fig.bottom = y + 265
    return fig

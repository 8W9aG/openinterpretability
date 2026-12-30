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

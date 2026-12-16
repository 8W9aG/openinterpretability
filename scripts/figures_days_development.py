"""The figures of papers/days-development, drawn from its results (issue #5061).

The x axis of each figure is the training step on a log scale. Step 0 has no logarithm,
so it sits one place left of step 16, after a break in the axis. Every mark is told apart
by its shape or line style and a label, never by colour alone.
"""

import math

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

DASH = ".dash{stroke-dasharray:6 4}.dots{stroke-dasharray:2 4}"
CYCLE = "9s"
HOLD_FROM = 85  # percent of the cycle after which the moving marks rest on the last step
ZERO_AT = 0.8  # where step 0 sits on the log10 axis, left of step 16 (1.2)
X_RANGE = (0.6, math.log10(143_000) + 0.1)
TICKS = (0, 16, 128, 1000, 10_000, 143_000)
DAYS = "A week has seven days and a year has twelve"
COPY = ("L3/H3", "L4/H0", "L4/H7")  # the verified route's copy heads (#4781)
INDUCTION = ("L3/H6", "L3/H5", "L3/H1", "L3/H0")  # days_development.INDUCTION_HEADS


def sx(step: int) -> float:
    """A step's place on the x axis: its log10, or :data:`ZERO_AT` for step 0.

    Args:
        step: The training step.
    """
    return math.log10(step) if step else ZERO_AT


def steps(rows: list[dict]) -> list[dict]:
    """The checkpoint rows, in step order.

    Args:
        rows: Result rows of the paper.
    """
    return sorted((r for r in rows if "step" in r), key=lambda r: r["step"])


def prompt(row: dict, text: str = DAYS) -> dict:
    """The entry of ``text`` in a checkpoint row.

    Args:
        row: One checkpoint row.
        text: The prompt to find.
    """
    return next(p for p in row["prompts"] if p["prompt"] == text)


def short(entry: dict) -> str:
    """A prompt's label: its right answer against the unit that it copies.

    Args:
        entry: A prompt entry with ``right`` and ``copied``.
    """
    return f"{entry['right'].strip()}, not {entry['copied'].strip()}"


def _x_axis(panel: Panel, labels: bool = True) -> None:
    """Gridlines at :data:`TICKS`, with labels below, and the break after step 0.

    Args:
        panel: The panel to draw on.
        labels: Whether to write the step labels.
    """
    fig = panel.figure
    for tick in TICKS:
        x = panel.x(sx(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        if labels:
            text = f"{tick // 1000}k" if tick >= 10_000 else f"{tick:,}"
            fig.text(x, panel.top + panel.height + 15, text, "small", "middle")
    gap = panel.x((ZERO_AT + 1.2) / 2)
    fig.line(gap - 3, panel.top + panel.height + 4, gap + 3, panel.top + panel.height - 4, "axis")


def _window(panel: Panel) -> None:
    """Shade steps 512 to 1,000, the interval with no checkpoint where the copy appears.

    Args:
        panel: The panel to draw on.
    """
    left, right = panel.x(math.log10(512)), panel.x(3.0)
    panel.figure.bar(left, panel.top, right - left, panel.height, "fwash")


def turn(rows: list[dict]) -> Figure:  # long-function: two panels, then motion
    """The " days" gap and the copy heads' induction scores against the step.

    Args:
        rows: Result rows of the paper.
    """
    ordered = steps(rows)
    fig = Figure(
        ['" days" overtakes " months" at the first checkpoint with induction heads'],
        [
            'Top: logit(" months") − logit(" days") at the answer position of "A week has',
            'seven days and a year has twelve". Above 0, " months" leads. Bottom: induction',
            "scores of the three copy heads, and of L3/H6, the strongest induction head. The",
            "band marks steps 512 to 1,000, where Pythia saves no checkpoint.",
        ],
        'Two panels over training steps on a log scale. In the top panel the gap is near 0 '
        'up to step 128, positive at steps 256 and 512, and negative from step 1,000 on. In '
        "the bottom panel the induction scores stay near 0.02 to step 512 and jump at step "
        "1,000. A dot steps along each line.",
    )
    fig.motion += DASH
    gaps = [prompt(r)["gap"] for r in ordered]
    top = Panel(fig, (80, fig.body_top + 30, 620, 170), X_RANGE, (-4.0, 2.0))
    _window(top)
    _x_axis(top, labels=False)
    top.grid_y((-4, -2, 0, 2), places=0)
    top.horizontal(0, "axis")
    top.head('logit(" months") − logit(" days")')
    xs = [sx(r["step"]) for r in ordered]
    top.curve(xs, gaps, "curve")
    for x, g in zip(xs, gaps, strict=True):
        fig.dot(top.x(x), top.y(g), 3, "ink")
    bottom = Panel(fig, (80, top.top + top.height + 50, 620, 170), X_RANGE, (0.0, 1.0))
    _window(bottom)
    _x_axis(bottom)
    bottom.grid_y((0, 0.5, 1.0), places=1)
    bottom.head("induction score")
    bottom.x_title("training step (log scale)")
    styles = {"L3/H3": "line sc1", "L4/H0": "line sc2 dash", "L4/H7": "line sc3 dots",
              "L3/H6": "line sneutral"}  # fmt: skip
    for head, cls in styles.items():
        bottom.curve(xs, [r["heads"][head]["induction_score"] for r in ordered], cls)
    frames = [
        (top, [(x, g) for x, g in zip(xs, gaps, strict=True)], "ink"),
        (bottom, [(x, r["heads"]["L4/H7"]["induction_score"]) for x, r in zip(xs, ordered,
                                                                              strict=True)],
         "fc3"),
    ]  # fmt: skip
    _animate(fig, frames, [r["step"] for r in ordered], top)
    y = bottom.top + bottom.height + 58
    x = 80
    for head, cls in styles.items():
        fig.line(x, y - 4, x + 26, y - 4, cls)
        fig.text(x + 32, y, head + (" (copy head)" if head in COPY else " (induction head)"))
        x += 150
    fig.bottom = y + 6
    return fig


def _animate(fig: Figure, frames: list, labels: list[int], first: Panel) -> None:
    """A dot on each line, stepping through the checkpoints, with a step counter.

    Args:
        fig: Target SVG figure.
        frames: ``(panel, points, class)`` for each moving dot.
        labels: The step of each frame.
        first: The panel above which the counter sits.
    """
    for i, (panel, points, cls) in enumerate(frames):
        stops = even_stops([translate(panel.x(x), panel.y(y)) for x, y in points], HOLD_FROM)
        last = stops[-1][1]
        fig.motion += animate(f"walk{i}", stops, CYCLE, timing="step-end", hold=last, rest=last)
        fig.dot(0, 0, 6, f"{cls} ring walk{i}")
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(labels), HOLD_FROM)]
    for (cls, css), step in zip(counter("stepnow", starts, CYCLE), labels, strict=True):
        fig.motion += css
        fig.text(first.left + first.width, first.top - 8, f"step {step:,}", f"small {cls}", "end")


def prompts(rows: list[dict]) -> Figure:
    """Each wrong prompt's gap logit(right) − logit(copied) against the step.

    Args:
        rows: Result rows of the paper.
    """
    ordered = steps(rows)
    names = [p["prompt"] for p in ordered[0]["prompts"]]
    fig = Figure(
        ["From step 1,000 the copied unit leads on all six prompts"],
        [
            "logit(right) − logit(copied) at the answer position, by training step (log",
            "scale). Above 0, the right unit leads. The band marks steps 512 to 1,000.",
        ],
        "Six small panels, one per wrong prompt, each a line over training steps. Before "
        "step 1,000 some lines are above 0 and some are below it. From step 1,000 on, every "
        "line stays below 0.",
    )
    xs = [sx(r["step"]) for r in ordered]
    for i, name in enumerate(names):
        col, line = i % 3, i // 3
        panel = Panel(fig, (64 + col * 232, fig.body_top + 34 + line * 220, 190, 150), X_RANGE,
                      (-7.0, 6.0))  # fmt: skip
        _window(panel)
        for tick in (-6, -3, 0, 3, 6):
            panel.figure.line(panel.left, panel.y(tick), panel.left + panel.width,
                              panel.y(tick), "axis" if tick == 0 else "grid")  # fmt: skip
            if col == 0:
                fig.text(panel.left - 6, panel.y(tick) + 4, f"{tick:+d}" if tick else "0",
                         "small", "end")  # fmt: skip
        for tick in (0, 1000, 143_000):
            x = panel.x(sx(tick))
            fig.text(x, panel.top + panel.height + 15, "143k" if tick > 10_000 else f"{tick:,}",
                     "small", "middle")  # fmt: skip
        entries = [prompt(r, name) for r in ordered]
        panel.head(short(entries[0]))
        panel.curve(xs, [e["gap"] for e in entries], "curve")
        if line == 1:
            panel.x_title("training step")
    fig.bottom += 20
    return fig


def heads_off(rows: list[dict]) -> Figure:
    """The change in the " days" gap when head sets are switched off, against the step.

    Args:
        rows: Result rows of the paper.
    """
    ordered = steps(rows)
    fig = Figure(
        ["The copy runs through other heads at first, and moves into the copy heads later"],
        [
            'The rise in logit(" months") − logit(" days") when a set of heads is switched off',
            "(output set to 0). Solid: the three copy heads. Dashed: the four strongest",
            "induction heads of the final model. Dotted: both sets.",
        ],
        "One panel over training steps on a log scale. Up to step 512 every line is near 0. "
        "From step 1,000 the induction heads' line is above the copy heads' line; later the "
        "copy heads' line rises.",
    )
    fig.motion += DASH
    xs = [sx(r["step"]) for r in ordered]
    series = {key: [prompt(r)[key]["gap"] - prompt(r)["gap"] for r in ordered]
              for key in ("heads_off", "induction_off", "both_off")}  # fmt: skip
    high = max(3.0, math.ceil(max(max(v) for v in series.values())))
    low = min(-1.0, math.floor(min(min(v) for v in series.values())))
    panel = Panel(fig, (80, fig.body_top + 30, 620, 220), X_RANGE, (low, high))
    _window(panel)
    _x_axis(panel)
    panel.grid_y(list(range(int(low), int(high) + 1)), places=0)
    panel.horizontal(0, "axis")
    panel.x_title("training step (log scale)")
    styles = {"heads_off": ("line sc1", "copy heads off"),
              "induction_off": ("line sc2 dash", "induction heads off"),
              "both_off": ("line sneutral dots", "both off")}  # fmt: skip
    for key, (cls, _) in styles.items():
        panel.curve(xs, series[key], cls)
    y = panel.top + panel.height + 58
    x = 80
    for cls, label in styles.values():
        fig.line(x, y - 4, x + 26, y - 4, cls)
        fig.text(x + 32, y, label)
        x += 200
    fig.bottom = y + 6
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: Result rows loaded from the paper's results file.
    """
    return {"turn.svg": turn(rows), "prompts.svg": prompts(rows), "heads-off.svg": heads_off(rows)}

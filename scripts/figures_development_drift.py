"""Figures for papers/post-plateau-drift, drawn from its results (issue #16473)."""

from __future__ import annotations

import math
from collections import defaultdict

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel

TICKS = (1, 10, 100, 1000, 10_000, 100_000)
CYCLE = "9s"
HOLD_FROM = 80  # percent of the cycle after which every moving dot rests on the last step
DASH = ".dash{stroke-dasharray:6 4}"


def _x(step: int) -> float:
    """A training step on a base-10 log axis, with step 0 at the left end.

    Args:
        step: Training step.

    Returns:
        ``log10(step + 1)``.
    """
    return math.log10(step + 1)


def _label(step: int) -> str:
    """A log-axis tick label for a training step.

    Args:
        step: Training step.

    Returns:
        The label, such as ``16k``.
    """
    return f"{step // 1000}k" if step >= 1000 else str(step)


def _steps(rows: list[dict], run: str) -> list[dict]:
    """The sorted step rows of one run.

    Args:
        rows: Paper result rows.
        run: Run name.

    Returns:
        Step rows sorted by step.
    """
    return sorted(
        (r for r in rows if r.get("table") == "step" and r["run"] == run),
        key=lambda r: r["step"],
    )


def _correlation(rows: list[dict], name: str, scope: str) -> dict | None:
    """The correlation row matching ``name`` and ``scope``, if present.

    Args:
        rows: Paper result rows.
        name: Correlation name.
        scope: Correlation scope.

    Returns:
        The row, or ``None``.
    """
    return next(
        (r for r in rows if r.get("table") == "correlation"
         and r["name"] == name and r["scope"] == scope),
        None,
    )  # fmt: skip


def _rho_text(row: dict | None) -> str:
    """A short correlation label for a figure, from a correlation row.

    Args:
        row: Correlation row or ``None``.

    Returns:
        The label, such as ``rho = 0.88``.
    """
    if row is None or row.get("rho") is None:
        return ""
    return f"Spearman rho = {row['rho']:.2f}"


def _log_panels(fig: Figure) -> tuple[Panel, Panel]:
    """The loss and pole-movement panels from step 4,000 on, with the 16k line.

    Args:
        fig: Figure being built.

    Returns:
        The left and right panels.
    """
    span = (_x(4_000) - 0.06, _x(150_000))
    left = Panel(fig, (64, fig.body_top + 28, 380, 240), span, (3.5, 3.9))
    right = Panel(fig, (504, fig.body_top + 28, 226, 240), span, (0.0, 0.30))
    for panel, head in ((left, "Next-token loss (nats)"), (right, "Pole movement")):  # fmt: skip
        panel.head(head)
        for tick in (10_000, 100_000):
            fig.line(panel.x(_x(tick)), panel.top, panel.x(_x(tick)), panel.top + panel.height,
                     "grid")  # fmt: skip
            fig.text(panel.x(_x(tick)), panel.top + panel.height + 15, _label(tick), "small",
                     "middle")  # fmt: skip
        panel.x_title("training step (log scale)")
        panel.vertical(_x(16_000), "dip")
    left.grid_y((3.6, 3.7, 3.8), places=1)
    right.grid_y((0.0, 0.1, 0.2, 0.3), places=1)
    fig.text(right.x(_x(16_000)) - 5, right.y(0.28), "step 16k", "small", "end")
    return left, right


def tail(rows: list[dict]) -> Figure:  # long-function: draws and animates the head figure
    """Mean loss and median per-pole tail loss, beside median pole movement.

    Args:
        rows: Paper result rows.

    Returns:
        The animated head figure.
    """
    all_steps = _steps(rows, "pythia-main")
    steps = [r for r in all_steps if r["step"] >= 4_000]
    movements = [(r["step"], r["movement_median"]) for r in all_steps
                 if r["movement_median"] is not None and r["prev_step"] >= 4_000]  # fmt: skip
    fig = Figure(
        ["Mean and per-pole tail loss both flatten after step 16,000,", "while poles keep moving"],
        [
            "Left: next-token loss on 300 fixed windows from step 4,000 on. Solid: the mean.",
            "Dashed: the median over 85 positive Pythia-70m poles of the tail loss on each",
            "pole's top 1% tokens. Right: the median pole movement (1 - r_prev) over the same",
            "85 poles between adjacent checkpoints from step 8,000 on. Moving dots step through",
            "the checkpoints.",
        ],
        "A mean loss curve and a median per-pole tail loss curve that both fall to a plateau "
        "by step 16,000, beside a pole-movement curve that stays above zero through step "
        "143,000.",
    )
    fig.motion += DASH
    left, right = _log_panels(fig)
    left.curve([_x(r["step"]) for r in steps], [r["loss"] for r in steps], "curve")
    left.curve(
        [_x(r["step"]) for r in steps],
        [r["tail_loss_final_top_median"] for r in steps],
        "line sc2 dash",
    )
    fig.line(left.x(_x(20_000)), left.y(3.842), left.x(_x(40_000)), left.y(3.842), "sneutral")
    fig.text(left.x(_x(46_000)), left.y(3.842) + 4, "mean loss", "small")
    fig.line(left.x(_x(20_000)), left.y(3.805), left.x(_x(40_000)), left.y(3.805),
             "line sc2 dash")  # fmt: skip
    fig.text(left.x(_x(46_000)), left.y(3.805) + 4, "median tail loss", "small")
    right.curve([_x(st) for st, _ in movements], [v for _, v in movements], "curve")
    # Animate: one dot for each loss curve and one for pole movement, all on measured steps.
    frames = {
        "losmean": [(_x(r["step"]), r["loss"]) for r in steps],
        "losstail": [(_x(r["step"]), r["tail_loss_final_top_median"]) for r in steps],
        "movement": [(_x(st), v) for st, v in movements],
    }
    for name, (panel, points) in {
        "losmean": (left, frames["losmean"]),
        "losstail": (left, frames["losstail"]),
        "movement": (right, frames["movement"]),
    }.items():
        stops = even_stops([translate(panel.x(x), panel.y(y)) for x, y in points], HOLD_FROM)
        last = stops[-1][1]
        fig.motion += animate(name, stops, CYCLE, timing="step-end", hold=last, rest=last)
        cls = {"losmean": "fc1 ring", "losstail": "fc2 ring", "movement": "ink"}[name]
        fig.dot(0, 0, 4, f"{cls} {name}")
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(steps), HOLD_FROM)]
    for (cls, css), step in zip(counter("stepnow", starts, CYCLE), (r["step"] for r in steps),
                                strict=True):  # fmt: skip
        fig.motion += css
        fig.text(right.left + right.width, right.top - 8, f"step {step:,}",
                 f"small {cls}", "end")  # fmt: skip
    fig.bottom = left.top + left.height + 36
    return fig


def _three_panels(fig: Figure) -> tuple[Panel, Panel, Panel]:
    """Three panels for the schedule figure.

    Args:
        fig: Figure being built.

    Returns:
        The left, middle and right panels.
    """
    top = fig.body_top + 28
    left = Panel(fig, (64, top, 205, 220), (0.6, 5.0), (0.0, 0.10))
    middle = Panel(fig, (64 + 205 + 24, top, 190, 220), (0.0, 80.0), (0.0, 1.0))
    right = Panel(fig, (64 + 205 + 24 + 190 + 24, top, 190, 220), (0.0, 80.0), (0.0, 3.0))
    return left, middle, right


def schedule(rows: list[dict]) -> Figure:  # long-function: draws three schedule panels
    """Movement, explanation failures and circuit size against the integrated learning rate.

    Args:
        rows: Paper result rows.

    Returns:
        The schedule figure.
    """
    late = _steps(rows, "pythia-late")
    main = _steps(rows, "pythia-main")
    intervals = [r for r in late if r["lr_sum_prev"] is not None]
    fig = Figure(
        [
            "Pole movement, explanation failures and circuit size fall",
            "as the integrated learning rate falls",
        ],
        [
            "Left: the 10 adjacent intervals of the 8,000-step late grid. Median movement of",
            "83 positive poles against the learning rate summed over the interval; the points",
            "follow the checkpoints in order. Middle: explanation failure rate of 84",
            "explanations against the integrated learning rate from step 0. Right: minimal 50%",
            "circuit size on a log scale, steps 512 to 143,000.",
        ],
        "Pole movement, explanation failure rate and agreement-circuit size all decline as "
        "the integrated learning rate rises; the movement on the late grid levels off near "
        "0.05 per interval.",
    )
    fig.motion += DASH
    left, middle, right = _three_panels(fig)
    left.head("Movement against integrated rate")
    middle.head("Explanation failure rate")
    right.head("Agreement circuit size")
    panels = (left, middle, right)
    for panel in panels:
        panel.x_title("integrated learning rate")

    xs = [r["lr_sum_prev"] for r in intervals]
    ys = [r["movement_median"] for r in intervals]
    left.curve(xs, ys, "line sneutral")
    for x, y in zip(xs, ys, strict=True):
        fig.dot(left.x(x), left.y(y), 3, "fc1 ring")
    left.grid_x((1, 2, 3, 4, 5), places=0)
    left.grid_y((0.0, 0.05, 0.10), places=2)
    corr = _correlation(rows, "movement_vs_lr_sum_prev", "pythia-late-post16")
    fig.text(left.x(4.9), left.y(0.095), _rho_text(corr), "small", "end")

    main_valid = [r for r in main if r["lr_cumulative"] is not None]
    middle.curve([r["lr_cumulative"] for r in main_valid],
                 [r["failure_rate"] for r in main_valid], "curve")  # fmt: skip
    for r in main_valid:
        fig.dot(middle.x(r["lr_cumulative"]), middle.y(r["failure_rate"]), 2.5, "fc1 ring")
    middle.grid_x((0, 20, 40, 60, 80), places=0)
    middle.grid_y((0.0, 0.5, 1.0), places=1)
    corr = _correlation(rows, "failure_rate_vs_lr_cumulative", "pythia-main-valid-steps")
    fig.text(middle.x(78), middle.y(0.92), _rho_text(corr), "small", "end")

    sva_steps = [r for r in main if r["sva_k50"] is not None and r["step"] >= 512]
    xs = [r["lr_cumulative"] for r in sva_steps]
    ys = [math.log10(r["sva_k50"]) for r in sva_steps]
    right.curve(xs, ys, "curve")
    for x, y in zip(xs, ys, strict=True):
        fig.dot(right.x(x), right.y(y), 2.5, "fc1 ring")
    right.grid_x((0, 20, 40, 60, 80), places=0)
    for value, label in ((1, "1"), (10, "10"), (100, "100"), (1000, "1000")):
        fig.line(right.left, right.y(math.log10(value)), right.left + right.width,
                 right.y(math.log10(value)), "grid")  # fmt: skip
        fig.text(right.left - 7, right.y(math.log10(value)) + 4, label, "small", "end")
    corr = _correlation(rows, "sva_k50_vs_lr_cumulative", "pythia-main-valid-steps")
    fig.text(right.x(78), right.y(2.75), _rho_text(corr), "small", "end")
    fig.bottom = left.top + left.height + 36
    return fig


def _late_sums(rows: list[dict]) -> tuple[list[float], list[float], list[float]]:
    """Per-pole totals over the late-grid intervals of movement, tail drop and active gain.

    Args:
        rows: Paper result rows.

    Returns:
        Three lists over the 83 positive poles: total movement, total tail loss drop and
        total active share gain.
    """
    by: dict[str, dict[int, dict]] = defaultdict(dict)
    for row in rows:
        if row.get("table") == "pole_step" and row["run"] == "pythia-late" and row["positive"]:
            by[row["slug"]][row["step"]] = row
    moves, tails, active = [], [], []
    for series in by.values():
        steps = sorted(series)
        moves.append(sum(series[b]["movement"] for b in steps[1:]))
        tails.append(sum(series[a]["tail_loss_final_top"] - series[b]["tail_loss_final_top"]
                         for a, b in zip(steps, steps[1:], strict=False)))  # fmt: skip
        active.append(sum(series[a]["active_share"] - series[b]["active_share"]
                          for a, b in zip(steps, steps[1:], strict=False)))  # fmt: skip
    return moves, tails, active


def decomposition(rows: list[dict]) -> Figure:
    """Late-grid movement against tail loss and active share changes.

    Args:
        rows: Paper result rows.

    Returns:
        The decomposition figure.
    """
    moves, tails, active = _late_sums(rows)
    # Sum each pole's interval changes across the late grid for the two panels.
    fig = Figure(
        ["Late pole movement barely tracks tail loss or active share changes"],
        [
            "Left: each of 83 positive late-grid poles. Total movement (sum of 1 - r_prev over",
            "the 10 intervals from step 64,000 to 143,000) against its total drop in tail loss",
            "on its final top 1% tokens. Right: the same movement against its total drop in",
            "active share. Each point is one pole.",
        ],
        "Two scatter plots of per-pole movement over the late grid against tail loss drop and "
        "active share drop; the points show a weak association and a slight negative one.",
    )
    left = Panel(fig, (64, fig.body_top + 28, 320, 230), (0.0, 2.1), (-0.20, 0.15))
    right = Panel(fig, (64 + 320 + 32, fig.body_top + 28, 320, 230), (0.0, 2.1), (-0.10, 0.03))
    for panel, head in (
        (left, "Movement against tail loss drop (nats)"),
        (right, "Movement against active share drop"),
    ):
        panel.head(head)
        panel.x_title("total pole movement (1 - r_prev)")
        panel.grid_x((0.0, 0.5, 1.0, 1.5, 2.0), places=1)
        panel.horizontal(0.0, "dip")
    left.grid_y((-0.20, -0.10, 0.0, 0.10), places=2)
    right.grid_y((-0.10, -0.05, 0.0), places=2)
    for x, y in zip(moves, tails, strict=True):
        fig.dot(left.x(x), left.y(y), 2.5, "fc1")
    for x, y in zip(moves, active, strict=True):
        fig.dot(right.x(x), right.y(y), 2.5, "fc2")
    for panel, name, scope in (
        (left, "movement_vs_tail_drop", "pythia-late-post16-per-pole"),
        (right, "movement_vs_active_share_gain", "pythia-late-post16-per-pole"),
    ):
        corr = _correlation(rows, name, scope)
        panel_top = panel.top + 14
        fig.text(panel.left + 8, panel_top, _rho_text(corr), "small")
    fig.bottom = left.top + left.height + 36
    return fig


def seeds(rows: list[dict]) -> Figure:  # long-function: draws the two cross-seed panels
    """Best-matched poles against the rotated reference, and same-index correlations.

    Args:
        rows: Paper result rows.

    Returns:
        The cross-seed figure.
    """
    poles = [r for r in rows if r.get("table") == "seed_pole"]
    summaries = sorted(
        (r for r in rows if r.get("table") == "seed_summary"), key=lambda r: r["seed"]
    )
    # The left panel compares each best match with its rotated reference.
    above = sum(1 for r in poles if r["above_rotated"])
    fig = Figure(
        [
            "Independent runs reach different neuron bases, though many poles",
            "have a matching neuron",
        ],
        [
            f"Left: each of {len(poles)} poles that passed review in PolyPythias seeds 1 to 9, by",
            "the rotated reference of its best match's layer (x) and its best correlation with",
            "any pole of the original run (y). Filled: above the reference.",
            "Right: same-index correlation over all neurons of each seed's six layers:",
            "median (filled dot) and 90th percentile (open dot).",
        ],
        f"Left: a scatter of {len(poles)} matched-pole correlations against their rotated "
        f"references, with {above} above the diagonal. Right: same-index correlations of "
        "all neurons by seed, with medians near zero and 90th percentiles under 0.2.",
    )
    left = Panel(fig, (64, fig.body_top + 28, 330, 230), (0.0, 0.9), (0.0, 0.9))
    right = Panel(fig, (64 + 330 + 44, fig.body_top + 28, 282, 230), (0.5, 9.5), (0.0, 0.6))
    left.head("Best match against rotated reference")
    left.x_title("rotated reference (Pearson correlation)")
    left.grid_x((0.0, 0.3, 0.6, 0.9), places=1)
    left.grid_y((0.0, 0.3, 0.6, 0.9), places=1)
    left.figure.line(left.x(0.0), left.y(0.0), left.x(0.9), left.y(0.9), "axis")
    fig.text(left.x(0.66), left.y(0.79), "equal", "small")
    for row in poles:
        cls = "fc1 ring" if row["above_rotated"] else "open sneutral"
        fig.dot(left.x(row["rotated"]), left.y(row["pearson"]), 2.8, cls)
    right.head("Same-index correlation by seed")
    right.x_title("PolyPythias seed")
    for tick in range(1, 10):
        fig.line(right.x(tick), right.top, right.x(tick), right.top + right.height, "grid")
        fig.text(right.x(tick), right.top + right.height + 15, str(tick), "small", "middle")
    right.grid_y((0.0, 0.2, 0.4, 0.6), places=1)
    for row in summaries:
        x = right.x(row["seed"])
        median, p90 = row["same_index_corr_median"], row["same_index_corr_p90"]
        if median is None or p90 is None:
            continue
        fig.line(x, right.y(median), x, right.y(p90), "range sc1")
        fig.dot(x, right.y(median), 3, "fc1 ring")
        fig.dot(x, right.y(p90), 3, "ink ring")
    fig.bottom = left.top + left.height + 36
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: Paper result rows.

    Returns:
        Mapping from file name to figure.
    """
    return {
        "tail.svg": tail(rows),
        "lr.svg": schedule(rows),
        "decomposition.svg": decomposition(rows),
        "seeds.svg": seeds(rows),
    }

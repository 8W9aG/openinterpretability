"""The figure of what the copy family's explanations cost (#5240).

It is drawn in papers/explanation-guided-fixes.

Its rows come from ``scripts/explanation_cost.py``, copied into the paper's results with the
table names ``explanation_cost`` and ``explanation_cost_day``.
"""

from datetime import date

from figure_svg import Figure, Panel


def _day(stamp: str) -> date:
    """Return the date of a day such as ``20261127``.

    Args:
        stamp: The day, as eight digits.
    """
    return date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8]))


def cumulative(days: list[dict]) -> tuple[list[int], list[int], list[int]]:
    """Return the day offsets and the running totals of all and of VERIFIED experiments.

    Args:
        days: The ``explanation_cost_day`` rows, in any order.

    Returns:
        The days since the first day, and the two running totals at the end of each day.
    """
    days = sorted(days, key=lambda r: r["day"])
    first = _day(days[0]["day"])
    xs, alls, verified = [], [], []
    for row in days:
        xs.append((_day(row["day"]) - first).days + 1)
        alls.append((alls[-1] if alls else 0) + row["experiments"])
        verified.append((verified[-1] if verified else 0) + row["verified"])
    return [0, *xs], [0, *alls], [0, *verified]


def explanation_cost(rows: list[dict]) -> Figure:
    """The experiments that ran while the copy family was explained (#5240, experiment 10).

    Args:
        rows: The paper's results, with ``explanation_cost`` and ``explanation_cost_day`` rows.

    Returns:
        The figure: the running totals of experiments and VERIFIED experiments by day, with
        the units that the explanations use as a reference line.
    """
    cost = next(r for r in rows if r["table"] == "explanation_cost")
    xs, alls, verified = cumulative([r for r in rows if r["table"] == "explanation_cost_day"])
    top = 500 * (alls[-1] // 500 + 1)
    fig = Figure(
        [f"Explaining {cost['prompts']} prompts took {cost['experiments_window']:,} experiments in "
         f"{xs[-1]} days, for {cost['new_units']} new units"],
        ["Running totals of Pythia-70m experiments from the start of #7005 to the frozen "
         "commit. The solid line is every experiment,",
         "the dashed line the ones that passed the review. The dotted line is the "
         f"{cost['distinct_units']} units that the explanations use."],
        f"After {xs[-1]} days: {alls[-1]} experiments, {verified[-1]} of them passed the "
        "review. The "
        f"explanations use {cost['distinct_units']} units, {cost['reused_units']} of them "
        "passed before the start.",
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 470, 260), (0, xs[-1]), (0, top))
    panel.grid_x(list(range(0, xs[-1] + 1, 2)), 0)
    panel.grid_y(list(range(0, top + 1, 500)), 0)
    panel.x_title("days since the start of #7005 (2026-11-26)")
    panel.horizontal(cost["distinct_units"], "line sneutral dot")
    fig.text(panel.x(0) + 6, panel.y(cost["distinct_units"]) - 6,
             f"{cost['distinct_units']} units used", "small")  # fmt: skip
    panel.curve(xs, alls, "line sc1")
    panel.curve(xs, verified, "line sc2 dash")
    end = panel.x(xs[-1]) + 8
    fig.text(end, panel.y(alls[-1]) + 4, f"all: {alls[-1]:,}", "small")
    fig.text(end, panel.y(verified[-1]) + 4, f"passed: {verified[-1]}", "small")
    fig.motion += ".dash{stroke-dasharray:6 4}.dot{stroke-dasharray:2 4}"
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"explanation-cost.svg": explanation_cost(rows)}

"""The figures of papers/verdict-prediction/README.md, from its results.jsonl (#3960).

The plan's own order is grey in every figure. The predictors are the first colour, and the
oracles of a known quality are the second.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "10s"
METHODS = (
    ("catboost", "gradient boosting", "c1"),
    ("logistic", "logistic regression", "c1"),
    ("catboost_embeddings", "boosting with text embeddings", "c1"),
    ("catboost_embeddings_no_agents", "embeddings, no agent identity", "c1"),
    ("verify_odds", "history strata", "c3"),
    ("layer", "layer alone", "c3"),
    ("base_rate", "base rate", "c3"),
)
SPLITS = (("unit", "held-out units"), ("model", "held-out model"), ("time", "newest 20%"))


def _find(rows: list[dict], table: str, **match) -> dict:
    """The one row of ``table`` whose fields equal ``match``.

    Args:
        rows: The paper's results.
        table: The table.
        **match: The fields to match.

    Returns:
        The row.
    """
    return next(
        r for r in rows if r["table"] == table and all(r.get(k) == v for k, v in match.items())
    )


def aucs(rows: list[dict]) -> Figure:
    """Each predictor's AUC on the three held-out splits.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    best = _find(rows, "auc", split="unit", method="catboost")["auc"]
    # One panel per split, with the methods in the same rows, so a reader compares across.
    odds = _find(rows, "auc", split="unit", method="verify_odds")["auc"]
    fig = Figure(
        ["Values known before review predict a pass far better", "than the unit's history alone"],
        [
            "Each dot is a method's AUC on attempts it never trained on. The line marks",
            "0.5, a guess.",
        ],
        f"Three panels. On held-out units, gradient boosting has an AUC of {best:.3f}, against "
        f"{odds:.3f} for the history strata.",
    )
    top, height = fig.body_top + 30, 22.0 * len(METHODS)
    for slot, (split, label) in enumerate(SPLITS):
        panel = Panel(fig, (230 + slot * 165, top, 140, height), (0.45, 0.8), (0, len(METHODS)))
        panel.grid_x([0.5, 0.6, 0.7, 0.8], 1)
        panel.vertical(0.5, "axis soft")
        panel.head(label)
        if slot == 1:
            panel.x_title("AUC")
        for i, (method, name, colour) in enumerate(METHODS):
            y = panel.y(len(METHODS) - i - 0.5)
            if slot == 0:
                fig.text(panel.left - 14, y + 4, name, "small", "end")
            value = _find(rows, "auc", split=split, method=method)["auc"]
            fig.line(panel.x(0.45), y, panel.x(value), y, f"s{colour} soft")
            fig.dot(panel.x(value), y, 4.5, f"f{colour}")
    fig.bottom = top + height + 40
    return fig


def calibration(rows: list[dict]) -> Figure:  # long-function: one figure, drawn mark by mark
    """The newest 20%'s Brier score and calibration error, raw and calibrated.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    base = _find(rows, "auc", split="time", method="base_rate")["brier"]
    # The base rate is the bar to beat, so the Brier panel draws it as a line.
    bars = (
        ("raw boosting", _find(rows, "calibration", split="time", probability="raw"), "neutral"),
        ("Venn–ABERS", _find(rows, "calibration", split="time", probability="venn_abers"), "c1"),
        (
            "tuned, Venn–ABERS",
            _find(rows, "calibration", split="time_tuned", probability="venn_abers"),
            "c1",
        ),
    )
    fig = Figure(
        [
            "Venn–ABERS and tuning bring the Brier score down to the base rate's,",
            "and halve the calibration error",
        ],
        [
            "The newest 20% of attempts, scored by a model fitted on the older ones. The",
            "grey line is the base rate's Brier score.",
        ],
        f"Two panels. The Brier score falls from {bars[0][1]['brier']:.3f} to "
        f"{bars[2][1]['brier']:.3f}, against {base:.3f} for the base rate. The calibration "
        f"error falls from {bars[0][1]['ece']:.3f} to {bars[2][1]['ece']:.3f}.",
    )
    top, height = fig.body_top + 30, 26.0 * len(bars)
    for slot, (key, label, high) in enumerate(
        (("brier", "Brier score", 0.25), ("ece", "calibration error", 0.2))
    ):
        panel = Panel(fig, (200 + slot * 270, top, 230, height), (0, high), (0, len(bars)))
        panel.grid_x([0, 0.1, 0.2], 1)
        panel.head(label)
        if key == "brier":
            panel.vertical(base, "dip")
        for i, (name, row, colour) in enumerate(bars):
            y = panel.y(len(bars) - i - 0.5)
            if slot == 0:
                fig.text(panel.left - 14, y + 4, name, "small", "end")
            fig.bar(panel.x(0), y - 7, panel.x(row[key]) - panel.x(0), 14, f"f{colour}")
    fig.bottom = top + height + 40
    return fig


def learning(rows: list[dict]) -> Figure:  # long-function: one figure, drawn mark by mark
    """The held-out AUC as the training set grows, on every row and on the pilot's setting.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    points = [r for r in rows if r["table"] == "learning"]
    shares = sorted({r["share"] for r in points})

    def mean(share: float, key: str) -> tuple[float, float]:
        """The mean training rows and score at one share.

        Args:
            share: The share of the training units.
            key: The result's field.
        """
        found = [r for r in points if r["share"] == share]
        return (
            sum(r["train_rows"] for r in found) / len(found),
            sum(r[key] for r in found) / len(found),
        )

    series = (
        ("auc", "every held-out attempt", "sc1", "fc1"),
        ("pilot_auc", "a Claude model on pythia-70m", "sc2", "fc2"),
    )
    first, last = mean(shares[0], "auc"), mean(shares[-1], "auc")
    doublings = math.log2(last[0] / first[0])
    per = {
        key: (mean(shares[-1], key)[1] - mean(shares[0], key)[1]) / doublings for key, *_ in series
    }
    fig = Figure(
        [
            f"More data raises the AUC slowly: about {per['auc']:.3f} per doubling,",
            f"and {per['pilot_auc']:.3f} in the pilot's setting",
        ],
        [
            "The mean AUC on held-out units, over 3 draws per share of the training units",
            "and 1 at the full set. Each step along the axis doubles the attempts.",
        ],
        f"Two lines rise slowly with the training attempts. Every held-out attempt goes from "
        f"{first[1]:.3f} at {first[0]:.0f} attempts to {last[1]:.3f} at {last[0]:.0f}.",
    )
    panel = Panel(fig, (80, fig.body_top + 20, 620, 220), (9.6, 12.0), (0.65, 0.78))
    panel.grid_y([0.66, 0.70, 0.74, 0.78], 2)
    for tick in (1000, 2000, 4000):  # a doubling axis, labelled in attempts
        panel.vertical(math.log2(tick), "axis soft")
        y = panel.top + panel.height + 18
        fig.text(panel.x(math.log2(tick)), y, f"{tick:,}", "small", "middle")
    panel.x_title("training attempts")
    for key, _, stroke, fill in series:
        xy = [(math.log2(x), y) for x, y in (mean(s, key) for s in shares)]
        fig.path([(panel.x(x), panel.y(y)) for x, y in xy], f"curve {stroke}")
        for x, y in xy:
            fig.dot(panel.x(x), panel.y(y), 4, fill)
        word = "every attempt" if key == "auc" else "pilot setting"  # no line rests on colour
        fig.text(panel.x(xy[-1][0]) - 8, panel.y(xy[-1][1]) - 10, word, "small", "end")
    fig.legend(panel.top + panel.height + 52, [(f, label) for _, label, _, f in series])
    fig.bottom = panel.top + panel.height + 56
    return fig


def paradox(rows: list[dict]) -> Figure:  # long-function: one figure, drawn mark by mark
    """Coverage after each experiment: the plan's order against next-attempt oracles.

    The three paths draw in together, one experiment at a time.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    plan = _find(rows, "replay", replay="replay-oracle-1.0-0", rule="first")
    perfect = _find(rows, "replay", replay="replay-oracle-1.0-0", rule="kelly_order_560")
    rough = _find(rows, "replay", replay="replay-oracle-0.7-0", rule="kelly_order_560")
    lines = (
        ("the plan's order", plan, "sneutral"),
        ("ranked by a perfect next-attempt predictor", perfect, "sc2"),
        ("ranked by a predictor of AUC 0.7", rough, "sc1"),
    )
    most = max(len(r["trace"]) for _, r, _ in lines)
    fig = Figure(
        [
            "A perfect predictor of the next attempt needs more experiments",
            "than the plan's own order",
        ],
        [
            "Coverage of the prompt after each experiment, in replays of a pilot run. The",
            "horizontal line is the coverage that the pilot's own experiments reached.",
        ],
        f"The plan's order reaches {plan['goal']:.3f} after {plan['experiments']:.0f} "
        f"experiments. Ranked by a perfect next-attempt predictor it needs "
        f"{perfect['experiments']:.0f}, and by one of AUC 0.7, {rough['experiments']:.0f}.",
    )
    panel = Panel(fig, (70, fig.body_top + 20, 600, 260), (0, most + 4), (0.1, 0.62))
    panel.grid_y([0.2, 0.3, 0.4, 0.5, 0.6], 1)
    panel.grid_x([0, 20, 40, 60, 80], 0)
    panel.horizontal(plan["goal"], "dip")
    fig.text(panel.x(1), panel.y(plan["goal"]) - 6, "the pilot's coverage", "small")
    ends = ("plan", "perfect", "AUC 0.7")  # a word at each line's end, so no line rests on colour
    for (_, row, cls), word in zip(lines, ends, strict=True):
        trace = row["trace"]
        for i in range(1, len(trace)):  # one segment per experiment, shown as it lands
            fig.line(
                panel.x(i),
                panel.y(trace[i - 1]),
                panel.x(i + 1),
                panel.y(trace[i]),
                f"curve {cls} p{i}",
            )
        fig.text(panel.x(len(trace)) + 6, panel.y(trace[-1]) + 4, word, f"small p{len(trace) - 1}")
    for i in range(1, most):
        fig.motion += reveal(f"p{i}", 5 + 85 * i / most, CYCLE)
    panel.x_title("experiments")
    x = 20.0
    for label, _, cls in lines:
        fig.line(
            x, panel.top + panel.height + 48, x + 18, panel.top + panel.height + 48, f"curve {cls}"
        )
        fig.text(x + 24, panel.top + panel.height + 52, label, "small")
        x += 40 + 5.6 * len(label)
    fig.bottom = panel.top + panel.height + 52
    return fig


def headroom(rows: list[dict]) -> Figure:  # long-function: one figure, drawn mark by mark
    """The experiments that each rule needs to reach the pilot's coverage.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    rules = (
        ("the plan's order", _find(rows, "replay", replay="kelly", rule="first"), "neutral"),
        (
            "expected gain, history strata",
            _find(rows, "replay", replay="kelly", rule="expected"),
            "c3",
        ),
        (
            "stop below 0.15, next attempt",
            _find(rows, "replay", replay="replay-skip", rule="skip_below_0.15"),
            "c1",
        ),
        (
            "Kelly's order, $560",
            _find(rows, "replay", replay="kelly", rule="kelly_order_560"),
            "c1",
        ),
        (
            "stop below 0.7, unit level",
            _find(rows, "replay", replay="replay-eventual", rule="skip_below_0.7"),
            "c1",
        ),
        (
            "Kelly on a unit's hazard, $1,120",
            _find(rows, "replay", replay="replay-hazard-kelly", rule="kelly_1120"),
            "c1",
        ),
        (
            "perfect next-attempt oracle",
            _find(rows, "replay", replay="replay-oracle-1.0-0", rule="kelly_order_560"),
            "c2",
        ),
        (
            "perfect unit-level oracle",
            _find(rows, "replay", replay="replay-oracle-eventual", rule="skip_below_0.5"),
            "c2",
        ),
    )
    # The plan's own order is the baseline, so its count is drawn as a line too.
    plan = rules[0][1]["experiments"]
    fig = Figure(
        [
            "Even a perfect unit-level oracle saves only 5 of the plan's",
            f"{plan:.0f} experiments on this prompt",
        ],
        [
            "The median experiments to reach the pilot's coverage, over the replays' seeds.",
            "The grey line is the plan's own order.",
        ],
        f"A bar chart. The plan's order needs {plan:.0f}. The best rule, a perfect unit-level "
        f"oracle, needs {rules[-1][1]['experiments']:.0f}, and a perfect next-attempt oracle "
        f"{rules[-2][1]['experiments']:.0f}.",
    )
    top, height = fig.body_top + 30, 24.0 * len(rules)
    panel = Panel(fig, (250, top, 430, height), (0, 90), (0, len(rules)))
    panel.grid_x([0, 30, 60, 90], 0)
    panel.vertical(plan, "dip")
    panel.x_title("experiments to the pilot's coverage")
    for i, (name, row, colour) in enumerate(rules):
        y = panel.y(len(rules) - i - 0.5)
        fig.text(panel.left - 12, y + 4, name, "small", "end")
        fig.bar(panel.x(0), y - 7, panel.x(row["experiments"]) - panel.x(0), 14, f"f{colour}")
        fig.text(panel.x(row["experiments"]) + 6, y + 4, f"{row['experiments']:g}", "small")
    fig.bottom = top + height + 40
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {
        "paradox.svg": paradox(rows),
        "auc.svg": aucs(rows),
        "calibration.svg": calibration(rows),
        "learning.svg": learning(rows),
        "headroom.svg": headroom(rows),
    }

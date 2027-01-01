"""The figures of papers/independent-verdict-ensembles/README.md, from its results.jsonl (#8225).

The virtual ensemble is grey and the independent ensemble is blue throughout. The first
figure builds up from the virtual bars to the independent ones, so the change of estimate is
the motion.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "10s"
SPLITS = (("unit", "held-out units"), ("time", "newest 20% by time"))
TERCILE = ("low", "middle", "high")


def table(rows: list[dict], name: str) -> list[dict]:
    """The rows of one table.

    Args:
        rows: The paper's results.
        name: The table's name.

    Returns:
        The matching rows.

    Examples:
        >>> table([{"table": "a"}, {"table": "b"}], "a")
        [{'table': 'a'}]
    """
    return [r for r in rows if r["table"] == name]


def uncertainty(rows: list[dict]) -> Figure:  # long-function: one panel and its bars
    """The Brier score in each knowledge tercile, for both ensembles and both splits.

    The virtual bars appear first in each panel, and the independent bars follow them.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = {(r["split"], r["estimate"]): r for r in table(rows, "uncertainty")}
    virtual_time = found[("time", "virtual")]["terciles"][-1]
    independent_time = found[("time", "independent")]["terciles"][-1]
    fig = Figure(
        [
            "Independent ensembles mark a wrong prediction more clearly",
            "than virtual ones",
        ],
        [
            "Brier score in the lowest, middle and highest tercile of each ensemble's",
            "knowledge uncertainty. Smaller is better. The bars appear virtual then independent.",
        ],
        f"Two panels of three grouped bars. On the newest attempts the Brier score rises from "
        f"{found[('time', 'virtual')]['terciles'][0]:.3f} to {virtual_time:.3f} for the virtual "
        f"ensemble, and from {found[('time', 'independent')]['terciles'][0]:.3f} to "
        f"{independent_time:.3f} for the independent one.",
    )
    top, height = fig.body_top + 32, 170.0
    for slot, (split, label) in enumerate(SPLITS):
        panel = Panel(fig, (110 + slot * 300, top, 240, height), (0, 0.32), (0, 3))
        panel.grid_x([0, 0.1, 0.2, 0.3], 2)
        panel.head(label)
        if slot == 1:
            panel.x_title("Brier score")
        for i, tercile in enumerate(TERCILE):
            y = panel.top + (i + 0.5) * height / 3
            if slot == 0:
                fig.text(panel.left - 12, y + 4, tercile, "small", "end")
            values = found[(split, "independent")]["terciles"][i]
            virtual = found[(split, "virtual")]["terciles"][i]
            classes = "v" if slot == 0 else "t"
            for value, cls, fill, offset in (
                (virtual, f"{classes}v", "neutral", -13),
                (values, f"{classes}i", "c1", 1),
            ):
                fig.bar(panel.x(0), y + offset, panel.x(value) - panel.x(0), 11, f"f{fill} {cls}")
                fig.text(panel.x(value) + 4, y + offset + 9, f"{value:.3f}", f"small {cls}")
    fig.legend(
        top + height + 38, [("fneutral", "virtual ensemble"), ("fc1", "independent ensemble")]
    )
    for cls, at in (("uv", 5), ("ui", 25), ("tv", 50), ("ti", 70)):
        fig.motion += reveal(cls, at, CYCLE)
    fig.bottom = top + height + 44
    return fig


def correlations(rows: list[dict]) -> Figure:
    """The Spearman correlation of each uncertainty estimate with the squared error.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = {(r["split"], r["estimate"]): r for r in table(rows, "uncertainty")}
    measures = (
        ("knowledge uncertainty", "spearman"),
        ("spread", "spread_spearman"),
    )
    top = 120.0
    row_height, group_gap, heading = 22.0, 24.0, 24.0
    height = 2 * (heading + 4 * row_height) + group_gap
    fig = Figure(
        [
            "The independent estimate follows the squared error more closely",
            "than the virtual one",
        ],
        [
            "Spearman correlation with squared error, by split. Knowledge is the mutual",
            "information; spread is the variance of the members' chances.",
        ],
        f"On held-out units, independent knowledge correlates "
        f"{found[('unit', 'independent')]['spearman']:.3f} with squared error, against "
        f"{found[('unit', 'virtual')]['spearman']:.3f} for virtual knowledge and "
        f"{found[('unit', 'virtual')]['spread_spearman']:.3f} for virtual spread.",
    )
    panel = Panel(fig, (230, top + 20, 400, height), (0, 0.6), (0, height))
    panel.grid_x([0, 0.2, 0.4, 0.6], 1)
    panel.x_title("Spearman correlation with squared error")
    y = panel.top
    for split, label in SPLITS:
        fig.text(20, y + 14, label, "head")
        y += heading
        for measure_name, field in measures:
            for estimate, colour in (("virtual", "neutral"), ("independent", "c1")):
                value = found[(split, estimate)][field]
                fig.text(panel.left - 12, y + 4, f"{measure_name}, {estimate}", "small", "end")
                fig.bar(panel.x(0), y - 6, panel.x(value) - panel.x(0), 12, f"f{colour}")
                fig.text(panel.x(value) + 5, y + 4, f"{value:.3f}", "small")
                y += row_height
        y += group_gap
    fig.bottom = panel.top + panel.height + 42
    return fig


def cost(rows: list[dict]) -> Figure:  # long-function: one dot plot and its legend
    """Seconds per fold for the virtual and independent ensembles on both splits.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = table(rows, "cost")
    top = 132.0
    row_height, heading, group_gap = 19.0, 22.0, 16.0
    height = 2 * heading + len(found) * row_height + group_gap
    fig = Figure(
        [
            "Ten regularised independent models cost about four times",
            "the virtual ensemble per fold",
        ],
        [
            "Seconds per fold to fit and predict each ensemble. Each row is one held-out",
            "fold; the grey dot is the virtual ensemble and the blue dot the independent one.",
        ],
        "A dot plot of seconds per fold. The median is 12.2 s for the virtual ensemble and "
        "44.1 s for the independent one on held-out units, and 6.7 s against 28.4 s on the "
        "newest 20%.",
    )
    panel = Panel(fig, (150, top, 470, height), (0, 60), (0, height))
    panel.grid_x([0, 20, 40, 60], 0)
    panel.x_title("seconds per fold")
    y = panel.top
    for split, label in SPLITS:
        fig.text(20, y + 14, label, "head")
        y += heading
        folds = [r for r in found if r["split"] == split]
        folds.sort(key=lambda r: r["fold"])
        for row in folds:
            fig.text(panel.left - 12, y + 4, f"fold {row['fold'] + 1}", "small", "end")
            fig.line(
                panel.x(row["virtual_seconds"]),
                y,
                panel.x(row["independent_seconds"]),
                y,
                "range sneutral soft",
            )
            fig.dot(panel.x(row["virtual_seconds"]), y, 4, "fneutral")
            fig.dot(panel.x(row["independent_seconds"]), y, 4, "fc1")
            fig.text(
                panel.x(row["independent_seconds"]) + 7,
                y + 4,
                f"{row['independent_seconds']:.0f}",
                "small",
            )
            y += row_height
        y += group_gap
    fig.legend(
        panel.top + panel.height + 44,
        [("fneutral", "virtual ensemble"), ("fc1", "independent ensemble")],
    )
    fig.bottom = panel.top + panel.height + 50
    return fig


def weighting(rows: list[dict]) -> Figure:  # long-function: three linked panels
    """The sweep ranking's held-out precision, AUC and uncertainty as the weight grows.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    found = table(rows, "weighting")
    relative = [r for r in found if r["mode"] == "relative"]
    base = next(r for r in found if r["mode"] == "none")
    relative = [base, *relative]
    series = (
        (
            "top-decile pass rate",
            "top_decile_rate",
            (0.44, 0.51),
            base["top_decile_rate"],
            [0.45, 0.47, 0.49, 0.51],
            2,
        ),
        (
            "AUC",
            "auc",
            (0.71, 0.74),
            base["auc"],
            [0.71, 0.72, 0.73, 0.74],
            2,
        ),
        (
            "top-decile mean knowledge",
            "top_decile_knowledge",
            (0.0, 0.01),
            base["top_decile_knowledge"],
            [0.0, 0.005, 0.01],
            3,
        ),
    )
    fig = Figure(
        [
            "Weighting the sweep ranking by knowledge uncertainty sends experiments",
            "to less certain poles but lowers held-out precision",
        ],
        [
            "Held-out scores as chance is multiplied by one plus the weight strength times",
            "knowledge divided by its median. The grey line is the unweighted ranking.",
        ],
        f"A three-panel line chart. As the relative weight rises from 0 to 4, the top-decile mean "
        f"knowledge rises from {base['top_decile_knowledge']:.4f} to "
        f"{relative[-1]['top_decile_knowledge']:.4f}, while the top-decile pass rate falls from "
        f"{base['top_decile_rate']:.3f} to {relative[-1]['top_decile_rate']:.3f} and the AUC from "
        f"{base['auc']:.3f} to {relative[-1]['auc']:.3f}.",
    )
    top, width, height = fig.body_top + 34, 170.0, 190.0
    for slot, (title, field, y_range, baseline, ticks, places) in enumerate(series):
        panel = Panel(fig, (85 + slot * 230, top, width, height), (0, 4), y_range)
        panel.grid_x([0, 1, 2, 3, 4], 0)
        panel.grid_y(ticks, places)
        panel.horizontal(baseline, "dip")
        panel.head(title)
        if slot == 1:
            panel.x_title("weight strength (multiples of median knowledge)")
        points = [(panel.x(r["strength"]), panel.y(r[field])) for r in relative]
        for i in range(1, len(points)):
            fig.line(*points[i - 1], *points[i], "curve sc1")
        for x, y in points:
            fig.dot(x, y, 4, "fc1")
        fig.text(
            points[-1][0] + 5,
            points[-1][1] + 4,
            f"{relative[-1][field]:.3f}"
            if field != "top_decile_knowledge"
            else f"{relative[-1][field]:.4f}",
            "small",
        )
    fig.bottom = top + height + 46
    return fig


def build(rows: list[dict]) -> dict:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {
        "uncertainty.svg": uncertainty(rows),
        "correlations.svg": correlations(rows),
        "cost.svg": cost(rows),
        "weighting.svg": weighting(rows),
    }

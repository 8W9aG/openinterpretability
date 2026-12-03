"""The figures of papers/unseen-neuron-types/README.md, from its results.jsonl (#3542).

The fine level is the first colour and the coarse level the second, in every figure.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "9s"
FLOOR = 0.005  # a curve has reached its end when it is this close to it


def _curve(rows: list[dict], level: str, sample: str) -> list[tuple[int, float]]:
    """The accumulation curve of one sample.

    Args:
        rows: The paper's results.
        level: ``coarse`` or ``fine``.
        sample: ``all`` or ``verified``.

    Returns:
        The draws and the mean kinds seen, in order, with the origin first.

    Examples:
        >>> _curve([{"table": "curve", "level": "fine", "sample": "all", "draws": 5,
        ...          "kinds": 2.0}], "fine", "all")
        [(0, 0.0), (5, 2.0)]
    """
    found = [(r["draws"], r["kinds"]) for r in rows if r["table"] == "curve"
             and r["level"] == level and r["sample"] == sample]  # fmt: skip
    return [(0, 0.0)] + found


def full_at(curve: list[tuple[int, float]]) -> int:
    """The first number of draws at which a curve is within 0.005 of its end.

    Args:
        curve: The draws and the mean kinds seen.

    Returns:
        The number of draws.

    Examples:
        >>> full_at([(0, 0.0), (10, 4.0), (20, 4.999), (30, 5.0)])
        20
    """
    end = curve[-1][1]
    return next(draws for draws, kinds in curve if kinds >= end - FLOOR)


def accumulation(rows: list[dict]) -> Figure:
    """The kinds seen against the draws, at both levels and for the VERIFIED poles.

    The three curves draw in together, one segment at a time.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    marks = (("fine", "all", "fine kinds, all draws", "sc1"),
             ("coarse", "all", "coarse kinds, all draws", "sc2"),
             ("fine", "verified", "fine kinds, VERIFIED poles", "sc3"))  # fmt: skip
    curves = {(lv, sm): _curve(rows, lv, sm) for lv, sm, *_ in marks}
    fine = curves["fine", "all"]
    last = max(c[-1][0] for c in curves.values())
    fig = Figure(
        [f"The mean count of kinds seen is within 0.005 of its final value after {full_at(fine):,}",
         "random draws, and stays there"],
        ["Mean kinds of neuron pole seen after each number of random draws, over 200 random",
         "orders of the draws. The coarse level has 15 kinds, the fine level 29."],
        "; ".join(f"{label}: {c[-1][1]:.0f} kinds, reached by {full_at(c):,} draws"
                  for (lv, sm), c, (_, _, label, _) in zip(curves, curves.values(), marks,
                                                            strict=True)),
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 650, 260), (0, last), (0, 32))
    panel.grid_y([0, 10, 20, 30], 0)
    panel.grid_x([0, 1000, 2000, 3000], 0)
    for key, (_, _, _, cls) in zip(curves, marks, strict=True):
        curve = curves[key]
        for i in range(1, len(curve)):
            fig.line(panel.x(curve[i - 1][0]), panel.y(curve[i - 1][1]), panel.x(curve[i][0]),
                     panel.y(curve[i][1]), f"curve {cls} p{i}")  # fmt: skip
    for i in range(1, max(len(c) for c in curves.values())):
        fig.motion += reveal(f"p{i}", 5 + 85 * i / (len(fine) - 1), CYCLE)
    panel.x_title("random draws")
    x = 20.0
    y = panel.top + panel.height + 52
    for _, _, label, cls in marks:
        fig.line(x, y - 4, x + 18, y - 4, f"curve {cls}")
        fig.text(x + 24, y, label, "small")
        x += 40 + 6.0 * len(label)
    fig.bottom = y
    return fig


def coverage(rows: list[dict]) -> Figure:
    """The estimated coverage of each model and third of its layers, at the fine level.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The groups are sorted from the lowest coverage.
    """
    groups = sorted((r for r in rows if r["table"] == "estimate" and r["level"] == "fine"
                     and ", " in r["sample"]), key=lambda r: r["coverage"])  # fmt: skip
    worst = groups[0]
    fig = Figure(
        [f"Coverage is above 0.98 in all but three samples, and lowest ({worst['coverage']:.2f})",
         f"in the few draws of {worst['sample'].split('/')[-1]}"],
        ["Estimated sample coverage, 1 − f₁/n, at the fine level, for each model and each third",
         "of its layers. The number beside each dot is the draws in that sample."],
        "; ".join(f"{r['sample']}: {r['coverage']:.3f} ({r['draws']} draws)" for r in groups),
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 24, 480, 20 * len(groups)), (0.9, 1.0),
                  (0, len(groups)))  # fmt: skip
    for tick in (0.9, 0.95, 1.0):
        x = panel.x(tick)
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 16, f"{tick:.2f}", "small", "middle")
    for i, row in enumerate(groups):
        y = panel.y(len(groups) - i - 0.5)
        fig.text(20, y + 4, row["sample"].split("/")[-1], "small")
        fig.dot(panel.x(row["coverage"]), y, 5, "fc1 ring")
        fig.text(panel.x(row["coverage"]) + 10, y + 4, str(row["draws"]), "small")
    panel.x_title("estimated sample coverage")
    fig.bottom = panel.top + panel.height + 52
    return fig


def clusters(rows: list[dict], co: bool = False) -> Figure:
    """The purity of each cluster, against the clear-code line and the null.

    Args:
        rows: The paper's results.
        co: Draw the clusters of co-activation (#8465), not those of example text.

    Returns:
        The figure. The clusters are sorted from the purest.
    """
    summary = next(r for r in rows if r["table"] == ("coactivation_summary" if co
                                                     else "cluster_summary"))  # fmt: skip
    found = sorted((r for r in rows if r["table"] == ("coactivation" if co else "cluster")),
                   key=lambda r: -r["purity"])  # fmt: skip
    what = "co-activation" if co else "example text"
    fig = Figure(
        [f"No cluster of {what} reaches a clear code: the purest is "
         f"{found[0]['purity']:.2f},", f"below the line at {summary['clear_at']:.2f}"],
        [f"Purity of each of {len(found)} clusters: the share of its poles with its commonest",
         "coarse code. The dark line is the clear-code level. The faint line is the shuffled",
         "mean."],
        f"purest {found[0]['purity']:.2f}, mean {summary['purity_mean']:.3f}, shuffled mean "
        f"{summary['null']['purity_mean']:.3f}, clear {summary['clear_at']:.2f}",
    )  # fmt: skip
    panel = Panel(fig, (70, fig.body_top + 20, 650, 230), (0, len(found)), (0, 0.8))
    panel.grid_y([0, 0.2, 0.4, 0.6, 0.8], 1)
    panel.horizontal(summary["clear_at"], "dip")
    panel.horizontal(summary["null"]["purity_mean"], "grid")
    width = panel.x(1) - panel.x(0) - 4
    for i, row in enumerate(found):
        fig.bar(panel.x(i) + 2, panel.y(0), width, panel.y(row["purity"]) - panel.y(0), "fc1")
    panel.x_title("clusters, from the purest")
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"accumulation.svg": accumulation(rows), "coverage.svg": coverage(rows),
            "clusters.svg": clusters(rows),
            "coactivation.svg": clusters(rows, co=True)}  # fmt: skip

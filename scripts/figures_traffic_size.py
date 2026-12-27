"""The figure on changes of equal relative size in papers/traffic-map/README.md (#6963).

It shows each tested site twice. On the left, every change has norm 1. On the right, each
change has the site's own weight norm. The marks are those of the paper's first figure:
circles, triangles and squares, so no point rests on colour alone.
"""

import math
import statistics

from figure_svg import Figure, Panel
from figures_traffic_map import _legend, _shape
from traffic_routes_stats import joined

COLOURS = {"decile": "c1", "head": "c2", "top": "c3"}
PANELS = (("absolute", "every change has norm 1"), ("relative", "norm of the site's own weights"))
FLOOR, HIGH = -2.7, 1.7  # log10 of the predictor: where "none" is drawn, and the axis's end


def _log(value: float) -> float:
    """log10 of the predictor, with smaller values and no traffic at :data:`FLOOR`.

    Args:
        value: Traffic times the norm of the change.
    """
    return max(math.log10(value), FLOOR) if value > 0 else FLOOR


def sizes(map_rows: list[dict], score_rows: list[dict], tests: dict[str, list[dict]]) -> Figure:
    """The flips at each site against its predictor, for the two sizes of change.

    Args:
        map_rows: The rows of ``results.jsonl``.
        score_rows: The rows of ``results.routes.jsonl``.
        tests: The rows of each size, by ``absolute`` and ``relative``.

    Returns:
        The figure.
    """
    sites = {size: joined(map_rows, score_rows, rows) for size, rows in tests.items()}
    mean = {size: {draw: statistics.mean(s["flips"] for s in part if s["draw"] == draw)
                   for draw in ("decile", "head")} for size, part in sites.items()}  # fmt: skip
    fig = Figure(
        ["At equal relative size, a change to an attention head flips",
         "far more explanations on average than a change to a neuron"],
        ["Each mark is one site of pythia-70m. Up: the explanations, of 176, that flip when",
         "Gaussian noise is added to the site. On the right: the mean of its noise seeds."],
        "Two scatters of the same sites, flips against traffic times the norm of the change. "
        f"With norm 1, heads flip {mean['absolute']['head']:.1f} on average and evenly drawn "
        f"neurons {mean['absolute']['decile']:.1f}. With each site's own norm, heads flip "
        f"{mean['relative']['head']:.1f} and neurons {mean['relative']['decile']:.1f}.",
    )  # fmt: skip
    high = max(s["flips"] for part in sites.values() for s in part) * 1.08
    top = fig.body_top + 36
    for i, (size, title) in enumerate(PANELS):
        panel = Panel(fig, (60 + i * 335, top, 290, 230), (FLOOR - 0.3, HIGH), (0, high))
        panel.head(title)
        panel.grid_y(range(0, int(high) + 1, 5), 0)
        for tick in (-2, -1, 0, 1):
            panel.vertical(tick, "grid")
            fig.text(panel.x(tick), top + 245, f"{10.0**tick:g}", "small", "middle")
        fig.text(panel.x(FLOOR), top + 245, "none", "small", "middle")
        panel.x_title("traffic × norm of the change (log scale)")
        for s in sites[size]:
            _shape(fig, s["draw"], panel.x(_log(s["traffic"])), panel.y(s["flips"]), 3.6,
                   f"f{COLOURS[s['draw']]} ring")  # fmt: skip
    _legend(fig, top + 230 + 52)
    return fig

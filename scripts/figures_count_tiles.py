"""The figures of papers/count-tiles/README.md, from its results.jsonl (#8516).

A filled mark is the measured pole or plane. An open mark is a null. The tile and the
ramps differ in their label as well as their colour.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "10s"
SHORT = {"openai-community/gpt2": "GPT-2", "EleutherAI/pythia-70m": "Pythia-70m",
         "Qwen/Qwen2.5-0.5B": "Qwen2.5-0.5B"}  # fmt: skip
SIGN = {"positive": "+", "negative": "−"}


def name(row: dict) -> str:
    """A pole's short name.

    Args:
        row: One pole's results.

    Returns:
        The model, layer, neuron and sign.

    Examples:
        >>> name({"model": "openai-community/gpt2", "layer": 1, "neuron": 2971,
        ...       "pole": "positive"})
        'GPT-2 L1/N2971+'
    """
    return f"{SHORT[row['model']]} L{row['layer']}/N{row['neuron']}{SIGN[row['pole']]}"


def scaled(values: list[float]) -> list[float]:
    """``values`` over their largest absolute value; all zeros stay zeros.

    Args:
        values: The values.

    Returns:
        The scaled values.

    Examples:
        >>> scaled([0.0, 2.0, 1.0])
        [0.0, 1.0, 0.5]
        >>> scaled([0.0, 0.0])
        [0.0, 0.0]
    """
    top = max((abs(v) for v in values), default=0.0)
    return [v / top if top else 0.0 for v in values]


def curve(rows: list[dict]) -> Figure:  # long-function: one figure, drawn in order
    """The position centroids of GPT-2 layer 1 in their first plane, sized by the tile pole.

    The points appear in order of position, so the curve draws itself.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    row = next(r for r in rows if r["model"] == "openai-community/gpt2" and r["layer"] == 1)
    pts = [(c[0], c[1]) for c in row["centroid_coords"]]
    tune = scaled(row["tuning_mean"])
    shares = row["centroid_variance_shares"]
    on = [row["values"][i] for i, t in enumerate(tune) if t >= 0.5]
    fig = Figure(
        [f"GPT-2's layer-1 position code bends through a plane, and {name(row)}",
         "fires on two short arcs of it"],
        ["Mean residual at layer 1's MLP input per 16-token bin of position, in the first two",
         f"principal components ({shares[0]:.0%} and {shares[1]:.0%} of the centroids' variance)."
         " Larger filled dots: stronger pole."],
        f"A path through {len(pts)} position centroids in the plane of their first two principal "
        f"components. The pole is at half its peak or more in bins {', '.join(on)}.",
    )  # fmt: skip
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    pad = 2.0
    panel = Panel(fig, (80, fig.body_top + 20, 600, 330),
                  (min(xs) - pad, max(xs) + pad), (min(ys) - pad, max(ys) + pad))  # fmt: skip
    panel.grid_x([round(v) for v in (min(xs), 0, max(xs))], 0)
    panel.grid_y([round(v) for v in (min(ys), 0, max(ys))], 0)
    for i in range(1, len(pts)):
        fig.line(panel.x(xs[i - 1]), panel.y(ys[i - 1]), panel.x(xs[i]), panel.y(ys[i]),
                 f"curve sneutral p{i}")  # fmt: skip
    for i, (x, y) in enumerate(pts):
        if tune[i] >= 0.05:
            fig.dot(panel.x(x), panel.y(y), 3 + 7 * tune[i], f"fc1 ring p{i}")
        else:
            fig.dot(panel.x(x), panel.y(y), 2.5, f"open sneutral p{i}")
        if i % 8 == 0 or i == len(pts) - 1:
            fig.text(panel.x(x) + 8, panel.y(y) - 6, row["values"][i].split("-")[0], f"small p{i}")
    for i in range(len(pts)):
        fig.motion += reveal(f"p{i}", 5 + 85 * i / (len(pts) - 1), CYCLE)
    panel.x_title("first principal component (labels: first position of the bin)")
    fig.text(20, panel.top - 6, "second principal component", "small")
    y = panel.top + panel.height + 56
    fig.dot(25, y - 4, 7, "fc1 ring")
    fig.text(38, y, "pole active (size: mean strength)", "small")
    fig.dot(260, y - 4, 2.5, "open sneutral")
    fig.text(270, y, "pole silent", "small")
    fig.bottom = y
    return fig


def tuning(rows: list[dict]) -> Figure:
    """Each pole's mean strength over its variable, with its 95% interval, one panel each.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    tiles = [name(r) for r in rows if r["tuning_shape"] == "tile"]
    ramps = sum(r["tuning_shape"] == "ramp" for r in rows)
    fig = Figure(
        [f"Only {len(tiles)} of {len(rows)} count and position poles is a tile, with a peak "
         "that falls",
         f"by half on both sides, and {ramps} rise or fall steadily along their range"],
        ["Each pole's mean strength at each value of its variable, over the top of its band. The",
         "band is a 95% bootstrap interval over texts. The label gives the shape of the curve."],
        "; ".join(f"{name(r)} ({r['variable']}): {r['tuning_shape']}, Spearman rho "
                  f"{r['tuning_rho']:.2f}" for r in rows),
    )  # fmt: skip
    cols, w, h, gap_x, gap_y = 3, 210, 80, 30, 62
    for n, row in enumerate(rows):
        left = 50 + (n % cols) * (w + gap_x)
        top = fig.body_top + 34 + (n // cols) * (h + gap_y)
        k = len(row["values"])
        panel = Panel(fig, (left, top, w, h), (0, k - 1), (0, 1.05))
        peak = max(row["tuning_hi"]) or 1.0
        mean = [v / peak for v in row["tuning_mean"]]
        lo = [v / peak for v in row["tuning_lo"]]
        hi = [v / peak for v in row["tuning_hi"]]
        band = [(panel.x(i), panel.y(v)) for i, v in enumerate(hi)]
        band += [(panel.x(i), panel.y(v)) for i, v in reversed(list(enumerate(lo)))]
        cls = "fc1" if row["tuning_shape"] == "tile" else "fc2"
        fig.shaded(band, cls, 0.25)
        panel.curve(range(k), mean, "line " + cls.replace("f", "s"))
        panel.grid_y([0, 1], 0, labels=n % cols == 0)
        fig.text(left, top - 22, name(row), "head")
        fig.text(left, top - 8, f"{row['variable']} · {row['tuning_shape']}", "small")
        fig.text(left, top + h + 14, row["values"][0], "small")
        fig.text(left + w, top + h + 14, row["values"][-1], "small", "end")
    fig.bottom = fig.body_top + 34 + ((len(rows) - 1) // cols + 1) * (h + gap_y) - 20
    return fig


def ablation(rows: list[dict]) -> Figure:
    """The share of each pole's tuning that survives a reset of the centroid plane.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The poles are sorted by the share that the plane keeps.
    """
    order = sorted(rows, key=lambda r: r["plane_kept"])
    below = sum(r["null_top_pcs"]["p_value"] < 0.05 and r["null_random"]["p_value"] < 0.05
                for r in rows)  # fmt: skip
    fig = Figure(
        [f"Resetting the centroid plane removes most of the tuning of {below} of {len(rows)} "
         "poles, and",
         "random planes, even among the top components, remove far less"],
        ["Share of a pole's between-value variance kept after a rank-2 reset at its MLP input.",
         "Filled dot: the centroid plane. Ring: median random plane. Bar: top-20-component",
         "random planes, 5% quantile to median."],
        "; ".join(f"{name(r)}: plane keeps {r['plane_kept']:.3f}, random median "
                  f"{r['null_random']['kept_median']:.3f}, top-component median "
                  f"{r['null_top_pcs']['kept_median']:.3f}" for r in order),
    )  # fmt: skip
    panel = Panel(fig, (230, fig.body_top + 20, 480, 22 * len(order)), (0, 1.1),
                  (0, len(order)))  # fmt: skip
    panel.grid_x([0, 0.25, 0.5, 0.75, 1.0], 2)
    for i, row in enumerate(order):
        y = panel.y(len(order) - i - 0.5)
        fig.text(20, y + 4, name(row), "small")
        top = row["null_top_pcs"]
        fig.line(panel.x(top["kept_q05"]), y, panel.x(top["kept_median"]), y, "range sc3")
        fig.dot(panel.x(min(row["null_random"]["kept_median"], 1.1)), y, 5, "open sc2")
        fig.dot(panel.x(row["plane_kept"]), y, 5, "fc1 ring")
    panel.x_title("share of tuning variance kept")
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict:
    """Every figure of the paper, by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figures.
    """
    return {"curve.svg": curve(rows), "tuning.svg": tuning(rows), "ablation.svg": ablation(rows)}

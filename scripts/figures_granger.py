"""The figures of papers/granger-development, drawn from its results (issue #4588)."""

from figure_motion import animate, counter, even_stops, translate
from figure_svg import Figure, Panel, number

CYCLE = "12s"
HOLD_FROM = 85  # percent of the cycle after which the moving marks rest on the last step
FRAME_EVERY = 4  # draw every fourth checkpoint as a frame, so the CSS stays small
CELL = 52  # side of one cell of the layer table, in pixels


def _main(rows: list[dict], table: str) -> list[dict]:
    """The rows of one table for the main series (the top windows).

    Args:
        rows: Result rows of the paper.
        table: Name of the table to keep.
    """
    return [r for r in rows if r["table"] == table and r.get("series", "top") == "top"]


def rates(by_layer: list[list[list[int]]]) -> list[list[float | None]]:
    """The share of the ordered pairs that are links, for each cause layer and effect layer.

    Args:
        by_layer: ``[pairs, links]`` by cause layer, then effect layer.
    """
    return [[links / pairs if pairs else None for pairs, links in row] for row in by_layer]


def _order_rate(by_layer: list[list[list[int]]], keep) -> float:
    """The link rate over the cells whose ``(cause, effect)`` layers ``keep`` accepts.

    Args:
        by_layer: ``[pairs, links]`` by cause layer, then effect layer.
        keep: Function of the two layers that returns True for a cell to count.
    """
    cells = [c for i, row in enumerate(by_layer) for j, c in enumerate(row) if keep(i, j)]
    pairs = sum(c[0] for c in cells)
    return sum(c[1] for c in cells) / pairs if pairs else 0.0


def _per(rate: float) -> str:
    """A rate as links per 10,000 pairs, with one decimal place.

    Args:
        rate: Share of the pairs that are links.
    """
    return f"{10_000 * rate:.1f}"


def _layer_title(up: float, down: float) -> str:
    """The finding of the layer figure: how the rate up the layers compares with down.

    Args:
        up: Link rate of the pairs whose cause is in a lower layer than its effect.
        down: Link rate of the pairs whose cause is in a higher layer than its effect.
    """
    if not down:
        return "Links point up the layers, and none point down"
    if up >= down:
        return f"Links point up the layers at {up / down:.1f} times the rate that they point down"
    return f"Links point down the layers at {down / up:.1f} times the rate that they point up"


def short(slug: str) -> str:
    """A pole's name for a figure: its layer, its neuron and its sign.

    Args:
        slug: Pole slug such as ``EleutherAI--pythia-70m/L3/N12-positive``.
    """
    layer, neuron, sign = slug.split("/")[-2:][0], *slug.split("/")[-1].split("-")
    return f"layer {layer[1:]}, neuron {neuron[1:]}, {sign} pole"


def layers(rows: list[dict]) -> Figure:
    """The link rate for each cause layer and effect layer, as a shaded table.

    Args:
        rows: Result rows of the paper.
    """
    structure = _main(rows, "structure")[0]
    table = structure["by_layer"]
    share = rates(table)
    links = sum(c[1] for row in table for c in row)
    up = _order_rate(table, lambda i, j: i < j)
    down = _order_rate(table, lambda i, j: i > j)
    same = _order_rate(table, lambda i, j: i == j)
    top = max(v for row in share for v in row if v is not None) or 1.0
    fig = Figure(
        [_layer_title(up, down)],
        [
            "The Granger links among the ordered pairs of Pythia-70m poles, by the layer of the",
            f"cause (row) and the layer of the effect (column). {links:,} links in all.",
            f"Links per 10,000 pairs: up the layers {_per(up)}, in one layer {_per(same)},",
            f"down the layers {_per(down)}. Each cell gives its links; its shade gives its rate.",
        ],
        f"A six by six table of links by cause layer and effect layer. Per 10,000 pairs, pairs "
        f"whose cause is in a lower layer give {_per(up)} links, pairs in one layer {_per(same)} "
        f"and pairs whose cause is in a higher layer {_per(down)}.",
    )  # fmt: skip
    left, top_y = 230, fig.body_top + 40
    fig.text(left + CELL * len(table) / 2, top_y - 22, "layer of the effect", "head", "middle")
    fig.text(left - 34, top_y + CELL * len(table) / 2, "layer of the cause", "head", "end")
    for i, row in enumerate(share):
        fig.text(left - 10, top_y + CELL * i + CELL / 2 + 4, str(i), "small", "end")
        fig.text(left + CELL * i + CELL / 2, top_y - 6, str(i), "small", "middle")
        for j, value in enumerate(row):
            x, y = left + CELL * j, top_y + CELL * i
            fig.bar(x + 1, y + 1, CELL - 2, CELL - 2, "fwash")
            if value:
                fig.marks.append(
                    f'<rect class="fc1" x="{x + 1:.1f}" y="{y + 1:.1f}" width="{CELL - 2}" '
                    f'height="{CELL - 2}" rx="1.5" fill-opacity="{0.08 + 0.92 * value / top:.2f}"/>'
                )  # fmt: skip
            label = "" if value is None else f"{table[i][j][1]:,}"
            fig.text(x + CELL / 2, y + CELL / 2 + 4, label, "ink" if value else "small", "middle")
    fig.text(left + CELL * len(table) + 14, top_y + 12, "links in", "small")
    fig.text(left + CELL * len(table) + 14, top_y + 28, "each cell", "small")
    fig.bottom = top_y + CELL * len(table) + 4
    return fig


def _bins(counts: list[int], width: int) -> dict[int, int]:
    """How many draws fall in each bin of ``width`` links, by the bin's left edge.

    Args:
        counts: Links found in each draw of a null.
        width: Width of one bin.
    """
    out: dict[int, int] = {}
    for c in counts:
        out[c // width * width] = out.get(c // width * width, 0) + 1
    return out


def nulls(rows: list[dict]) -> Figure:
    """The observed number of links against the two nulls' draws.

    Args:
        rows: Result rows of the paper.
    """
    found = {r["kind"]: r for r in _main(rows, "null")}
    observed = found["shift"]["observed"]
    high = max([observed, *found["shift"]["counts"], *found["shuffle"]["counts"]]) * 1.08 + 1
    width = max(1, round(high / 40))
    peak = max(max(_bins(r["counts"], width).values()) for r in found.values())
    draws = found["shift"]["draws"]
    fig = Figure(
        [f"The real series give {observed:,} links; no null draw gives more than "
         f"{max(r['max'] for r in found.values()):,}"],
        [
            f"Each bar counts the null draws ({draws} for each null) that found that many links.",
            "Shift: each pole's series turns round by a random offset, so each series keeps its",
            "own order but the poles no longer line up in time. Shuffle: each series is reordered.",
            "The line marks the links that the real series give.",
        ],
        f"Two histograms of link counts under a circular-shift null and a shuffle null, "
        f"with a line at the {observed:,} links that the real series give.",
    )  # fmt: skip
    for k, kind in enumerate(("shift", "shuffle")):
        panel = Panel(fig, (64 + k * 350, fig.body_top + 30, 300, 200), (0, high), (0, peak))
        panel.head(f"{kind.capitalize()} null: p = {number(found[kind]['p_value'], 3)}")
        ticks = [round(high * f / 4 / width) * width for f in range(4)]
        panel.grid_x(sorted(set(ticks)), places=0)
        panel.x_title("links found")
        for edge, n in _bins(found[kind]["counts"], width).items():
            fig.bar(panel.x(edge), panel.y(n), panel.x(width) - panel.x(0) - 1,
                    panel.y(0) - panel.y(n), "fneutral")  # fmt: skip
        panel.vertical(observed, "curve")
        fig.text(panel.x(observed) - 4, panel.top + 12, f"real: {observed:,}", "small", "end")
    return fig


def pair_series(series_rows: list[dict], cause: str, effect: str) -> list[tuple[int, float, float]]:
    """``(step, cause, effect)`` for one link, from the measured series, by step.

    Args:
        series_rows: Rows of the measurement file.
        cause: Slug of the cause pole.
        effect: Slug of the effect pole.
    """
    value = {(r["slug"], r["step"]): r["top"] for r in series_rows if r["table"] == "pole"
             and r["slug"] in (cause, effect)}  # fmt: skip
    steps = sorted({r["step"] for r in series_rows if r["table"] == "loss"})
    return [(st, value[cause, st], value[effect, st]) for st in steps]


def _span(values: list[float]) -> tuple[float, float]:
    """A y range with a margin of a tenth of the data's spread on each side.

    Args:
        values: Data values to cover.
    """
    low, high = min(values), max(values)
    pad = (high - low) / 10 or 1.0
    return low - pad, high + pad


def pair(rows: list[dict], series_rows: list[dict]) -> Figure:
    """The strongest link's two series over training, with marks that step through them.

    Args:
        rows: Result rows of the paper.
        series_rows: Rows of the measurement file.
    """
    link = _main(rows, "link")[0]
    points = pair_series(series_rows, link["cause"], link["effect"])
    fig = Figure(
        ["The strongest link: one pole's change predicts another's change later"],
        [
            f"The mean peak activation of each pole on its top windows, at {len(points)} checkpoints.",
            f"The test chose {link['lag']} lag(s) of the cause's change; p = {link['p']:.1e}.",
            "A ring steps through every fourth checkpoint.",
        ],
        f"Two series of peak activation over {len(points)} checkpoints, for the cause "
        f"({short(link['cause'])}) above and the effect ({short(link['effect'])}) below.",
    )  # fmt: skip
    span = (0, 143_000)
    panels = []
    for k, (name, cls) in enumerate(((link["cause"], "sc1"), (link["effect"], "sc2"))):
        ys = [p[1 + k] for p in points]
        panel = Panel(fig, (64, fig.body_top + 30 + k * 170, 672, 120), span, _span(ys))
        panel.head(f"{'Cause' if k == 0 else 'Effect'}: {short(name)}")
        panel.grid_x((0, 35_000, 70_000, 105_000, 140_000), thousands=True)
        low, high = panel.y_range
        panel.grid_y((low + (high - low) * 0.1, high - (high - low) * 0.1), places=2)
        panel.curve([p[0] for p in points], ys, f"line {cls}")
        panels.append(panel)
    panels[-1].x_title("training step")
    _animate(fig, panels, points[::FRAME_EVERY] + ([points[-1]] if len(points) % FRAME_EVERY != 1
                                                    else []))  # fmt: skip
    return fig


def _animate(fig: Figure, panels: list[Panel], frames: list[tuple[int, float, float]]) -> None:
    """Rings that step through the frames on both panels, and a counter that names the step.

    The rings jump from checkpoint to checkpoint, so they show no value that was not
    measured. With motion off, each ring rests on the last step.

    Args:
        fig: Figure to add the marks and the CSS to.
        panels: The cause panel, then the effect panel.
        frames: ``(step, cause, effect)`` for each frame.
    """
    for k, panel in enumerate(panels):
        name = f"ringdot{k}"
        stops = even_stops([translate(panel.x(st), panel.y(f[k])) for st, *f in frames],
                           HOLD_FROM)  # fmt: skip
        last = stops[-1][1]
        fig.motion += animate(name, stops, CYCLE, timing="step-end", hold=last, rest=last)
        fig.dot(0, 0, 5, f"ink ring {name}")
    starts = [float(at[:-1]) for at, _ in even_stops([""] * len(frames), HOLD_FROM)]
    for (cls, css), (step, *_) in zip(counter("stepnow", starts, CYCLE), frames, strict=True):
        fig.motion += css
        fig.text(panels[0].left + panels[0].width, panels[0].top - 8, f"step {step:,}",
                 f"small {cls}", "end")  # fmt: skip


def build(rows: list[dict], series_rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: Result rows of the paper.
        series_rows: Rows of the measurement file.
    """
    return {"layers.svg": layers(rows), "nulls.svg": nulls(rows),
            "pair.svg": pair(rows, series_rows)}  # fmt: skip

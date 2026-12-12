"""The figures of papers/copy-head-attention, drawn from its results (issue #5060).

Every mark is told apart by its shape, its place or a label, never by colour alone. Key-side
marks are blue and query-side marks orange, and each row's label names its side too.
"""

import statistics

from figure_motion import animate, translate
from figure_svg import Figure, Panel

CYCLE = "6s"
SHOWN = 5  # writers drawn per head and side in the parts figure
SIDE_CLASS = {"key": "c1", "query": "c2"}


def heads(rows: list[dict]) -> list[str]:
    """The copy heads' names, in the results' order.

    Args:
        rows: Prompt rows of the results.
    """
    return [h["head"] for h in rows[0]["heads"]]


def mean_parts(rows: list[dict], index: int, side: str) -> list[tuple[str, float]]:
    """Each writer's mean part as a share of the mean margin, largest first.

    Args:
        rows: Prompt rows of the results.
        index: The head's index in each row's ``heads``.
        side: ``"key"`` or ``"query"``.
    """
    margin = statistics.mean(r["heads"][index]["margin"] for r in rows)
    names = rows[0]["heads"][index][side]
    shares = [(n, statistics.mean(r["heads"][index][side][n] for r in rows) / margin)
              for n in names]  # fmt: skip
    return sorted(shares, key=lambda s: -s[1])


def ablation_means(rows: list[dict], index: int, side: str) -> dict:
    """The mean attention to the unit over the prompts.

    It gives the clean value, the value with the top writers ablated, and one value per random
    draw.

    Args:
        rows: Prompt rows of the results.
        index: The head's index in each row's ``heads``.
        side: ``"key"`` or ``"query"``.
    """
    entries = [r["heads"][index] for r in rows]
    draws = len(entries[0]["ablation"][side]["random"])
    return {"clean": statistics.mean(e["attention"] for e in entries),
            "top": statistics.mean(e["ablation"][side]["attention"] for e in entries),
            "random": sorted(statistics.mean(e["ablation"][side]["random"][d] for e in entries)
                             for d in range(draws))}  # fmt: skip


def swaps(rows: list[dict]) -> Figure:  # long-function: three panels with shared rows
    """The attention to the unit after each one-word swap, per head and prompt.

    Args:
        rows: Prompt rows of the results.
    """
    names = ["the prompt", *(s["swap"] for s in rows[0]["heads"][0]["swaps"])]
    sides = ["", *(s["side"] for s in rows[0]["heads"][0]["swaps"])]
    fig = Figure(
        ["The copy heads need a count word at the answer and a content word at the unit"],
        [
            "Attention from the answer position to the first clause's unit, when one word is",
            "swapped. Dot: one prompt (filled: wrong, ring: control). Tick: the median.",
            "Blue rows change the first clause (key side), orange rows the second (query side).",
        ],
        "Three panels, one per copy head, with one row per swap. A function word in the "
        "unit's place, or an adjective in place of the answer's count word, drops the "
        "attention to near 0 for every head. Another count word at the answer keeps it.",
    )
    row_h, top = 22, fig.body_top + 34
    # The panels share their rows, so only the first panel draws the swap labels.
    for i, name in enumerate(heads(rows)):
        panel = Panel(fig, (232 + i * 172, top, 136, row_h * len(names)), (0, 1), (0, 1))
        panel.head(name)
        panel.grid_x([0, 0.5, 1])
        if i == 1:
            panel.x_title("attention to the unit")
        for j, label in enumerate(names):
            y = top + row_h * j + row_h / 2
            cls = SIDE_CLASS.get(sides[j], "neutral")
            if i == 0:
                fig.text(panel.left - 12, y + 4, label, "", "end")
            values = []
            for r in rows:
                h = r["heads"][i]
                v = h["attention"] if j == 0 else h["swaps"][j - 1]["attention"]
                values.append(v)
                fig.dot(panel.x(v), y, 3, f"f{cls} soft" if r["wrong"] else f"open s{cls}")
            med = statistics.median(values)
            fig.line(panel.x(med), y - 7, panel.x(med), y + 7, "range sneutral")
    fig.bottom = top + row_h * len(names) + 10
    return fig


def parts(rows: list[dict]) -> Figure:
    """The largest writers of each copy head's key and query, as shares of the margin.

    Args:
        rows: Prompt rows of the results.
    """
    fig = Figure(
        ["Earlier heads write the keys, and MLPs write the queries"],
        [
            "Each writer's mean part of the attention score margin to the unit over the nine",
            "prompts, divided by the mean margin. The parts of all writers sum to 1.",
        ],
        "Three rows of two panels, one row per copy head. On the key side the layer-0 MLP and "
        "L2/H1 lead for L3/H3 and L4/H7. On the query side MLPs lead: the layer-0 MLP for "
        "L3/H3 and the layer-3 MLP for the two layer-4 heads.",
    )
    bar_h, gap = 16, 44
    top = fig.body_top + 34
    for i, name in enumerate(heads(rows)):
        y0 = top + i * (SHOWN * bar_h + gap)
        for k, side in enumerate(("key", "query")):
            panel = Panel(fig, (150 + k * 330, y0, 230, SHOWN * bar_h), (0, 0.6), (0, 1))
            panel.head(f"{name}, {side} side")
            if i == 2:
                panel.grid_x([0, 0.2, 0.4, 0.6])
                panel.x_title("share of the margin")
            else:
                for t in (0, 0.2, 0.4, 0.6):
                    panel.vertical(t, "grid")
            for j, (writer, share) in enumerate(mean_parts(rows, i, side)[:SHOWN]):
                y = y0 + j * bar_h
                fig.bar(panel.x(0), y + 2, panel.x(share) - panel.x(0), bar_h - 4,
                        f"f{SIDE_CLASS[side]}")  # fmt: skip
                fig.text(panel.left - 8, y + bar_h - 4, writer, "small", "end")
                fig.text(panel.x(share) + 4, y + bar_h - 4, f"{share:.2f}", "small")
    return fig


def ablation(rows: list[dict]) -> Figure:
    """The attention to the unit before and after mean-ablating each side's top writers.

    Args:
        rows: Prompt rows of the results.
    """
    fig = Figure(
        ["Removing the query's top three writers pulls the copy heads away from the unit"],
        [
            "Mean attention to the unit over the nine prompts. Ring: the model. The moving dot",
            "goes to the attention with the side's three largest writers mean-ablated. Line:",
            "20 random sets of three writers of the same layers, with its median as a tick.",
        ],
        "Six rows, one per copy head and side. Ablating the query's top writers drops the "
        "attention from 0.32 to 0.08, 0.72 to 0.29 and 0.99 to 0.22, below every random set. "
        "On the key side the drop is smaller, and for L4/H0 near the random range.",
    )
    row_h = 36
    labels = [(i, name, side) for i, name in enumerate(heads(rows)) for side in ("key", "query")]
    panel = Panel(fig, (200, fig.body_top + 20, 500, row_h * len(labels)), (0, 1), (0, 1))
    panel.grid_x([0, 0.25, 0.5, 0.75, 1], places=2)
    panel.x_title("attention to the unit")
    for j, (i, name, side) in enumerate(labels):
        y = panel.top + row_h * j + row_h / 2
        m = ablation_means(rows, i, side)
        cls = SIDE_CLASS[side]
        fig.text(panel.left - 12, y + 4, f"{name}, {side} writers", "", "end")
        fig.line(panel.x(m["random"][0]), y, panel.x(m["random"][-1]), y, "range sneutral")
        med = statistics.median(m["random"])
        fig.line(panel.x(med), y - 6, panel.x(med), y + 6, "range sneutral")
        fig.dot(panel.x(m["clean"]), y, 6, f"open s{cls}")
        start, end = translate(panel.x(m["clean"]), y), translate(panel.x(m["top"]), y)
        stops = [("0%", start), ("20%", start), ("70%", end)]
        fig.motion += animate(f"drop{j}", stops, CYCLE, timing="ease-in-out", hold=end, rest=end)
        fig.dot(0, 0, 4, f"f{cls} drop{j}")
    fig.legend(panel.top + panel.height + 50, [("open sneutral", "the model"),
               ("fneutral", "top three writers ablated")], x=200)  # fmt: skip
    fig.bottom = panel.top + panel.height + 56
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures by file name.

    Args:
        rows: Prompt rows of the results.
    """
    return {"swaps.svg": swaps(rows), "parts.svg": parts(rows), "ablation.svg": ablation(rows)}

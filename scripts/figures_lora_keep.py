"""The figures of papers/lora-keep/README.md, from its results.jsonl (#6890).

The shapes and the grid are those of papers/random-change-keep (figures_random_change_keep).
"""

from figure_motion import counter
from figure_svg import Figure, Panel
from figures_random_change_keep import (
    CELL,
    COLUMNS,
    CYCLE,
    GAP,
    _cell,
    _mark,
    flipped,
    pole_order,
    summaries,
)

MODEL = "Qwen/Qwen2.5-0.5B"
# An adapter is a circle in the first colour; its matched random change is a triangle.
ARMS = (
    ("lora_attn", "attention only"),
    ("lora_mlp", "MLP only"),
    ("lora_all", "all linear layers"),
)
SHAPES = {"adapter": ("instruct", "c1"), "random": ("random", "c2")}


def keep(rows: list[dict]) -> Figure:
    """The keep share of each arm and of its random change, one mark for each seed.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    adapters = {a: summaries(rows, MODEL, a) for a, _ in ARMS}
    nulls = {a: summaries(rows, MODEL, f"{a}_random") for a, _ in ARMS}
    lowest = min(r["keep_share"] for got in adapters.values() for r in got)
    fig = Figure(
        ["A merged LoRA adapter keeps most explanations, and fewer",
         "than a random low-rank change of the same size"],
        ["Each mark is one seed's share of passing explanations that still pass their tests,",
         "with a 95% interval. A random change has its adapter's rank and norm in each matrix."],
        f"A panel with three rows, one for each place of the adapter. Each row has the adapter's "
        f"three seeds and its random change's three seeds. The lowest keep share of any adapter "
        f"is {lowest:.3f}.",
    )  # fmt: skip
    top, height = fig.body_top + 30, 150
    panel = Panel(fig, (190, top, 450, height), (0.8, 1.0), (0, len(ARMS)))
    panel.grid_x([0.8, 0.85, 0.9, 0.95, 1.0], 2)
    panel.x_title("share of explanations that keep")
    for i, (arm, label) in enumerate(ARMS):
        y = panel.y(len(ARMS) - i - 0.5)
        fig.text(panel.left - 14, y + 4, label, "small", "end")
        for kind, got, offset in (("adapter", adapters[arm], -9), ("random", nulls[arm], 9)):
            which, colour = SHAPES[kind]
            for j, r in enumerate(got):
                dy = offset + (j - (len(got) - 1) / 2) * 4
                low, high = r["keep_ci95"]
                fig.line(panel.x(low), y + dy, panel.x(high), y + dy, f"range s{colour} soft")
                _mark(fig, which, panel.x(r["keep_share"]), y + dy, 3.0, f"f{colour} ring")
    bottom = top + height + 50
    x = 20.0
    for kind, label in (
        ("adapter", "merged LoRA adapter"),
        ("random", "random change, same rank and norm"),
    ):
        which, colour = SHAPES[kind]
        _mark(fig, which, x + 5, bottom - 4, 5, f"f{colour}")
        fig.text(x + 15, bottom, label)
        x += 30 + 6.4 * len(label)
    fig.bottom = bottom
    return fig


def flips(rows: list[dict]) -> Figure:
    """Which poles flip under each arm's first seed, one frame for each arm.

    Args:
        rows: The paper's results.

    Returns:
        The figure. It steps through the arms and rests on the last.
    """
    order = pole_order(rows, MODEL)
    frames = [(arm, label) for arm, label in ARMS]
    sets = [flipped(rows, MODEL, arm, 0) for arm, _ in frames]
    near = set(order[: len(order) // 4])
    fig = Figure(
        ["Adapters flip mostly the poles near a gate, and",
         "the adapter on all linear layers flips the most"],
        [f"Each cell is one of the {len(order)} passing poles, nearest a gate first. "
         "A filled cell flips:",
         "it passes its test prompts on the base model and fails on the adapted one."],
        f"A grid of {len(order)} cells, in rows of {COLUMNS}, ordered by how far each pole's "
        f"base readings sit above the nearer gate. The frames step through the three arms at "
        f"seed 0. They flip {min(map(len, sets))} to {max(map(len, sets))} poles, and "
        f"{min(len(s & near) for s in sets)} to {max(len(s & near) for s in sets)} of them lie "
        f"in the first quarter of the grid.",
    )  # fmt: skip
    left, top = 40.0, fig.body_top + 34
    for i in range(len(order)):
        fig.bar(*_cell(i, left, top), CELL, CELL, "fwash")
    starts = [100 * i / len(frames) for i in range(len(frames))]
    which, colour = SHAPES["adapter"]
    for (cls, css), (_, label), got in zip(counter("frame", starts, CYCLE), frames, sets,
                                           strict=True):  # fmt: skip
        fig.motion += css
        fig.text(left, top - 12, f"adapter on {label}: {len(got)} flip", f"head {cls}")
        for i, slug in enumerate(order):
            if slug in got:
                x, y = _cell(i, left, top)
                _mark(fig, which, x + CELL / 2, y + CELL / 2, 5.2, f"f{colour} {cls}")
    bottom = _cell(len(order) - 1, left, top)[1] + CELL + GAP + 20
    fig.text(left, bottom, "Poles run left to right, then down: the nearest to a gate at the "
             "top left, the furthest at the bottom.", "small")  # fmt: skip
    fig.bottom = bottom
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"keep.svg": keep(rows), "flips.svg": flips(rows)}

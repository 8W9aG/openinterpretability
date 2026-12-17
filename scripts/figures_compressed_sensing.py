"""The figures of papers/compressed-sensing-units/README.md, from its results.jsonl (#5602).

Each prompt has one colour in every figure, in the order of the results.
"""

import math

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "9s"
COLOURS = ("1", "2", "3")
TARGET = 0.9


def label(row: dict) -> str:
    """The prompt's model and its first noun, as a label.

    Args:
        row: A row of results.

    Returns:
        The label.

    Examples:
        >>> label({"model": "EleutherAI/pythia-70m", "prompt": "The sun rises in the"})
        'pythia-70m, “sun”'
        >>> label({"model": "Qwen/Qwen2.5-0.5B", "prompt": "A week has seven days"})
        'Qwen2.5-0.5B, “week”'
    """
    return f"{row['model'].split('/')[-1]}, “{row['prompt'].split()[1]}”"


def _prompts(rows: list[dict]) -> list[tuple[dict, list[dict]]]:
    """Each prompt's greedy row and its sensing rows, in the order of the results.

    Args:
        rows: The paper's results.

    Returns:
        The pairs.
    """
    found = []
    for greedy in (r for r in rows if r["table"] == "greedy"):
        same = [r for r in rows if r["table"] == "sensing" and r["model"] == greedy["model"]
                and r["prompt"] == greedy["prompt"]]  # fmt: skip
        found.append((greedy, same))
    return found


def at_keep(sensing: list[dict], keep: float) -> list[dict]:
    """The sensing rows with keep probability ``keep``, by the number of masks.

    Args:
        sensing: One prompt's sensing rows.
        keep: The keep probability.

    Returns:
        The rows.

    Examples:
        >>> [r["m"] for r in at_keep([{"keep": 0.5, "m": 9}, {"keep": 0.2, "m": 4},
        ...                           {"keep": 0.5, "m": 3}], 0.5)]
        [3, 9]
    """
    return sorted((r for r in sensing if r["keep"] == keep), key=lambda r: r["m"])


def hybrid_cost(sensing: list[dict]) -> int | None:
    """The fewest forward passes for the hybrid to reach the target at keep 0.5.

    The cost is the masks plus the passes of the greedy plan on the screened units.

    Args:
        sensing: One prompt's sensing rows.

    Returns:
        The passes, or None when no number of masks reaches the target.

    Examples:
        >>> hybrid_cost([{"keep": 0.5, "m": 100, "hybrid": {"reached": False, "forward": 9}},
        ...              {"keep": 0.5, "m": 800, "hybrid": {"reached": True, "forward": 50}}])
        850
        >>> hybrid_cost([{"keep": 0.5, "m": 100, "hybrid": {"reached": False, "forward": 9}}])
    """
    costs = [r["m"] + r["hybrid"]["forward"] for r in at_keep(sensing, 0.5)
             if r["hybrid"]["reached"]]  # fmt: skip
    return min(costs, default=None)


def recovery_cost(sensing: list[dict]) -> int | None:
    """The fewest forward passes for the L1 fit's own sets to reach the target at keep 0.5.

    The cost is the masks plus one pass for each nested set, up to the first that reaches it.

    Args:
        sensing: One prompt's sensing rows.

    Returns:
        The passes, or None when no number of masks reaches the target.

    Examples:
        >>> recovery_cost([{"keep": 0.5, "m": 3200, "l1_to_0.9": 342}])
        3542
        >>> recovery_cost([{"keep": 0.5, "m": 3200, "l1_to_0.9": None}])
    """
    costs = [r["m"] + r[f"l1_to_{TARGET}"] for r in at_keep(sensing, 0.5)
             if r[f"l1_to_{TARGET}"] is not None]  # fmt: skip
    return min(costs, default=None)


def _legend(fig: Figure, y: float, prompts) -> None:
    """A row of short lines in each prompt's colour, with its label.

    Args:
        fig: The figure.
        y: The row's baseline, in pixels.
        prompts: The prompts' greedy rows.
    """
    x = 20.0
    for colour, row in zip(COLOURS, prompts, strict=False):
        fig.line(x, y - 4, x + 18, y - 4, f"curve sc{colour}")
        fig.text(x + 24, y, label(row), "small")
        x += 50 + 6.0 * len(label(row))
    fig.bottom = y


def recovery(rows: list[dict]) -> Figure:
    """The best coverage of the L1 fit's sets against the masks, and greedy's passes.

    The curves grow one number of masks at a time.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    prompts = _prompts(rows)
    ms = [r["m"] for r in at_keep(prompts[0][1], 0.5)]
    fig = Figure(
        ["The greedy plan reaches the target in a few hundred forward passes,",
         "and thousands of random keep-masks mostly do not"],
        ["Best coverage of the sets that the L1 fit ranks, against the masks it needs",
         "(each unit kept with p = 0.5). Each dot is the greedy plan. Log scale."],
        "; ".join(f"{label(g)}: greedy {g['size']} units in {g['forward']} passes; L1 best "
                  + ", ".join(f"{max(r['l1_best'], 0):.2f} at {r['m']}" for r in at_keep(s, 0.5))
                  for g, s in prompts),
    )  # fmt: skip
    low, high = math.log10(40), math.log10(4000)
    panel = Panel(fig, (70, fig.body_top + 20, 640, 260), (low, high), (-0.05, 1.05))
    panel.grid_y([0, 0.25, 0.5, 0.75, 1.0], 2)
    for tick in (50, 100, 200, 400, 800, 1600, 3200):
        x = panel.x(math.log10(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 15, str(tick), "small", "middle")
    panel.horizontal(TARGET, "dip")
    fig.text(panel.left + 4, panel.y(TARGET) - 5, f"target {TARGET}", "small")
    for colour, (greedy, sensing) in zip(COLOURS, prompts, strict=False):
        found = at_keep(sensing, 0.5)
        for i in range(1, len(found)):
            a, b = found[i - 1], found[i]
            fig.line(panel.x(math.log10(a["m"])), panel.y(max(a["l1_best"], 0)),
                     panel.x(math.log10(b["m"])), panel.y(max(b["l1_best"], 0)),
                     f"curve sc{colour} p{i}")  # fmt: skip
        fig.dot(panel.x(math.log10(greedy["forward"])), panel.y(greedy["path"][-1]), 6,
                f"fc{colour} ring")  # fmt: skip
    for i in range(1, len(ms)):
        fig.motion += reveal(f"p{i}", 5 + 85 * i / (len(ms) - 1), CYCLE)
    panel.x_title("forward passes: random masks, or the greedy plan's passes for a dot")
    _legend(fig, panel.top + panel.height + 56, [g for g, _ in prompts])
    return fig


def passes(rows: list[dict]) -> Figure:
    """For each prompt, the forward passes that each method needs to reach the target.

    Args:
        rows: The paper's results.

    Returns:
        The figure. The axis is logarithmic.
    """
    prompts = _prompts(rows)
    marks = (("greedy plan", "fc1"), ("masks, then greedy on the screen", "fc2"),
             ("masks, then the L1 sets alone", "fc3"))  # fmt: skip
    costs = [[g["forward"], hybrid_cost(s), recovery_cost(s)] for g, s in prompts]

    fig = Figure(
        ["The greedy plan reaches the target in the fewest forward passes",
         "on every prompt"],
        [f"Forward passes to a coverage of {TARGET}, for each method at its cheapest number",
         "of masks (p = 0.5, log scale). A method with no mark never reaches the target."],
        "; ".join(f"{label(g)}: " + ", ".join(f"{name} {'not reached' if c is None else c}"
                                    for (name, _), c in zip(marks, cost, strict=True))
                  for (g, _), cost in zip(prompts, costs, strict=True)),
    )  # fmt: skip
    panel = Panel(fig, (190, fig.body_top + 24, 520, 34 * len(prompts)),
                  (math.log10(200), math.log10(8000)), (0, len(prompts)))  # fmt: skip
    for tick in (200, 500, 1000, 2000, 5000):
        x = panel.x(math.log10(tick))
        fig.line(x, panel.top, x, panel.top + panel.height, "grid")
        fig.text(x, panel.top + panel.height + 16, str(tick), "small", "middle")
    for i, (greedy, _) in enumerate(prompts):
        y = panel.y(len(prompts) - i - 0.5)
        fig.text(20, y + 4, label(greedy), "small")
        values = costs[i]
        shown = [v for v in values if v is not None]
        fig.line(panel.x(math.log10(min(shown))), y, panel.x(math.log10(max(shown))), y, "grid")
        for value, (_, cls) in zip(values, marks, strict=True):
            if value is not None:
                fig.dot(panel.x(math.log10(value)), y, 5, f"{cls} ring")
    panel.x_title("forward passes")
    fig.legend(panel.top + panel.height + 56, [(c, name) for name, c in marks])
    fig.bottom = panel.top + panel.height + 56
    return fig


def keep(rows: list[dict]) -> Figure:
    """The L1 fit's best coverage and held-out R² against the keep probability.

    Args:
        rows: The paper's results.

    Returns:
        The figure, with one panel for each measure.
    """
    prompts = _prompts(rows)
    m = max(r["m"] for _, s in prompts for r in s if r["keep"] != 0.5)
    sweeps = [sorted((r for r in s if r["m"] == m), key=lambda r: r["keep"]) for _, s in prompts]

    fig = Figure(
        ["A better first-order fit does not give a better set:",
         "the fit explains the masks, not the answer"],
        [f"{m} random masks at each keep probability p. Left: the best coverage of the",
         "sets that the L1 fit ranks. Right: the fit's R² on the masks that it did not see."],
        "; ".join(f"{label(g)}: " + ", ".join(f"p {r['keep']} best {r['l1_best']:.2f} R² "
                                              f"{r['l1_r2']:.2f}" for r in found)
                  for (g, _), found in zip(prompts, sweeps, strict=True)),
    )  # fmt: skip
    for j, (key, head) in enumerate((("l1_best", "best coverage"), ("l1_r2", "held-out R²"))):
        panel = Panel(fig, (70 + j * 340, fig.body_top + 40, 280, 220), (0.1, 1.0),
                      (-0.05, 1.05))  # fmt: skip
        panel.head(head)
        panel.grid_y([0, 0.25, 0.5, 0.75, 1.0], 2)
        panel.grid_x([0.2, 0.5, 0.8, 0.95], 2)
        if key == "l1_best":
            panel.horizontal(TARGET, "dip")
        for colour, found in zip(COLOURS, sweeps, strict=False):
            panel.curve([r["keep"] for r in found], [max(r[key], 0) for r in found],
                        f"curve sc{colour}")  # fmt: skip
            for r in found:
                fig.dot(panel.x(r["keep"]), panel.y(max(r[key], 0)), 4, f"fc{colour} ring")
        panel.x_title("keep probability p")
    _legend(fig, fig.bottom + 56, [g for g, _ in prompts])
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """Return the paper's figures by file name.

    Args:
        rows: The paper's results.

    Returns:
        Each figure by its file name in ``media/``.
    """
    return {"recovery.svg": recovery(rows), "passes.svg": passes(rows), "keep.svg": keep(rows)}

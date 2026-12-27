"""The figure of the route level against the behaviour level (#5240, experiment 11).

It is drawn in papers/explanation-guided-fixes. Its rows come from
``scripts/route_vs_behaviour.py``, copied into the paper's results with the table name
``route_prompt``.
"""

import math

from figure_svg import Figure, Panel
from figures_explanation_fixes import _shape

SPLITS = (  # each split: its key and its label
    ("train", "train wrong copies"),
    ("heldout", "held-out wrong copies"),
    ("retain", "right copies (retain)"),
    ("other", "outside the family"),
)
LOW, HIGH = -3.0, 2.0  # the x axis: log10 of the KL at the answer position, in nats
ROW = 46  # the height of one split's row, in pixels


def log_kl(value: float) -> float:
    """The log10 of a KL, clipped to the axis.

    Args:
        value: The KL, in nats.

    Returns:
        A value from :data:`LOW` to :data:`HIGH`.

    Examples:
        >>> log_kl(10.0), log_kl(0.0), log_kl(1e6)
        (1.0, -3.0, 2.0)
    """
    return min(max(math.log10(max(value, 1e-9)), LOW), HIGH)


def jitter(i: int) -> float:
    """A fixed offset from -1 to 1 for the ``i``-th mark of a row, so marks do not hide.

    Args:
        i: The mark's place in its row.

    Returns:
        The offset.

    Examples:
        >>> [jitter(i) for i in range(4)]
        [-1.0, -0.333, 0.333, 1.0]
    """
    return round(-1 + 2 * (i % 4) / 3, 3)


def counts(rows: list[dict], split: str) -> dict[str, int]:
    """The prompts of one split, the routes broken, and the answers changed.

    Args:
        rows: The ``route_prompt`` rows.
        split: The split.

    Returns:
        The counts.

    Examples:
        >>> counts([{"split": "a", "broken": True, "changed": False}], "a")
        {'n': 1, 'broken': 1, 'changed': 0}
    """
    part = [r for r in rows if r["split"] == split]
    return {"n": len(part), "broken": sum(r["broken"] for r in part),
            "changed": sum(r["changed"] for r in part)}  # fmt: skip


def _row(fig: Figure, panel: Panel, centre: float, label: str, part: list[dict],
         c: dict[str, int]) -> None:  # fmt: skip
    """Draw one split's row: its name, a mark per prompt, and its counts at the right.

    Args:
        fig: The figure.
        panel: The panel.
        centre: The row's centre on the y axis.
        label: The split's name.
        part: The split's prompts.
        c: The split's counts, from :func:`counts`.
    """
    fig.text(panel.left - 8, panel.y(centre) + 4, label, "small", "end")
    for i, r in enumerate(part):
        x, y = panel.x(log_kl(r["kl"])), panel.y(centre) + 12 * jitter(i)
        if r["broken"]:
            _shape(fig, "triangle", x, y, 3.5, "fc1")
        else:
            _shape(fig, "circle", x, y, 3.5, "open sc2")
    right = panel.left + panel.width + 10
    fig.text(right, panel.y(centre) - 2, f"{c['broken']} of {c['n']} broken", "small")
    fig.text(right, panel.y(centre) + 12,
             f"{c['changed']} answer{'' if c['changed'] == 1 else 's'} changed",
             "small")  # fmt: skip


def route_behaviour(rows: list[dict]) -> Figure:
    """Each explained prompt's KL at the answer, by split, marked by its route's reading.

    Args:
        rows: The paper's results, with ``route_prompt`` rows.

    Returns:
        The figure: one row per split, a filled triangle for a broken route and an open
        circle for a kept route, with the counts named at the right of each row.
    """
    prompts = [r for r in rows if r["table"] == "route_prompt"]
    n = {s: counts(prompts, s) for s, _ in SPLITS}
    wrong = [n[s] for s in ("train", "heldout")]
    missed = sum(c["n"] - c["broken"] for c in wrong)
    fig = Figure(
        [f"The chosen fix breaks the routes of {n['retain']['broken']} of {n['retain']['n']} "
         "right copies whose answer it keeps, and keeps",
         f"the routes of {missed} wrong copies whose answer it changes"],
        ["Each mark is one explained prompt under the chosen fix: its KL divergence at the "
         "answer position (log scale).",
         "A filled triangle is a route that the interference report counts as broken, an open "
         "circle a route that it keeps."],
        "; ".join(f"{label}: {n[s]['n']} prompts, {n[s]['broken']} routes broken, "
                  f"{n[s]['changed']} answers changed" for s, label in SPLITS),
    )  # fmt: skip
    top = fig.body_top + 20
    height = ROW * len(SPLITS)
    panel = Panel(fig, (170, top, 380, height), (LOW, HIGH), (0, len(SPLITS)))
    panel.grid_x([-3, -2, -1, 0, 1, 2], 0)
    panel.x_title("log10 KL at the answer position (nats)")
    for k, (split, label) in enumerate(SPLITS):
        _row(fig, panel, len(SPLITS) - k - 0.5, label,
             [r for r in prompts if r["split"] == split], n[split])  # fmt: skip
    legend = top + height + 50
    _shape(fig, "triangle", 175, legend - 4, 4, "fc1")
    fig.text(185, legend, "route broken", "small")
    _shape(fig, "circle", 300, legend - 4, 4, "open sc2")
    fig.text(310, legend, "route kept", "small")
    fig.bottom = legend + 16
    return fig


def build(rows: list[dict]) -> dict:
    """Return the figure by its file name.

    Args:
        rows: The paper's results.

    Returns:
        The figure, by its file name in ``media/``.
    """
    return {"route-behaviour.svg": route_behaviour(rows)}

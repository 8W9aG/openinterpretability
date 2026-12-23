"""The figure of papers/revise-baseline/README.md, from its results.jsonl (#6399).

Every row has its label beside it, and each group of rows has its name above it.
"""

from figure_motion import reveal
from figure_svg import Figure, Panel

CYCLE = "10s"
TITLE = [
    "A second attempt verifies about one unit in three, so the circuit's six of seven",
    "is well above the baseline for second attempts",
]


def percent(share: float) -> str:
    """A share as a percentage with one decimal place.

    Args:
        share: A share from 0 to 1.

    Examples:
        >>> percent(0.3114)
        '31.1%'
    """
    return f"{100 * share:.1f}%"


def revise_rates(rows: list[dict]) -> Figure:  # long-function: one figure, drawn row by row
    """The share of follow-ups that verify, by model and layer half, with the circuit's.

    Args:
        rows: The paper's results.

    Returns:
        The figure.
    """
    rates = [r for r in rows if r["table"] == "rate"]
    # The groups run from the whole base to the circuit, so each reveal adds one comparison.
    circuit = [r for r in rows if r["table"] == "circuit" and "model" not in r][0]
    groups = (
        ("All follow-ups", [r for r in rates if r["by"] == "all"], "c1"),
        ("By layer half", [r for r in rates if r["by"] == "half"], "c1"),
        ("By model", [r for r in rates if r["by"] == "model"], "c1"),
        (
            "The agreement circuit's second attempts",
            [{**circuit, "group": "7 units", "by": "c"}],
            "c3",
        ),
    )
    fig = Figure(
        TITLE,
        [
            "Share of follow-ups that pass review, with 95% Wilson intervals. The dot is the share",
            "and the line is the interval. The circuit's row is the seven units of Qwen2.5-0.5B.",
        ],
        "; ".join(
            f"{r.get('group', 'all')}: {r['verified']} of {r['n']}"
            for _, items, _ in groups
            for r in items
        ),
    )
    sub, gap = 22, 30
    height = sum(len(items) * sub + gap for _, items, _ in groups)
    panel = Panel(fig, (330, fig.body_top + 20, 380, height), (0, 1), (0, 1))
    panel.grid_x([0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
    y = panel.top
    for g, (name, items, colour) in enumerate(groups):
        fig.text(20, y + 14, name, f"head g{g}")
        y += gap - 2
        for r in items:
            label = str(r.get("group", "all")).split("/")[-1]
            fig.text(30, y + 4, label, f"small g{g}")
            fig.line(panel.x(r["low"]), y, panel.x(r["high"]), y, f"range s{colour} g{g}")
            fig.dot(panel.x(r["verified"] / r["n"]), y, 5, f"f{colour} ring g{g}")
            fig.text(
                panel.x(r["high"]) + 8,
                y + 4,
                f"{percent(r['verified'] / r['n'])} ({r['verified']}/{r['n']})",
                f"small g{g}",
            )
            y += sub
        y += 2
    for g in range(len(groups)):
        fig.motion += reveal(f"g{g}", 5 + 22 * g, CYCLE)
    panel.x_title("share of follow-ups that pass review")
    fig.bottom = panel.top + panel.height + 40
    return fig


def build(rows: list[dict]) -> dict[str, Figure]:
    """The paper's figures, by file name.

    Args:
        rows: The paper's results.
    """
    return {"rates.svg": revise_rates(rows)}
